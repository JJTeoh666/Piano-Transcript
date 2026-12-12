"""One bounded CPU architecture inspection, isolated from the dashboard process."""

import inspect

import json

from pathlib import Path

import sys

def inspect_architecture(entry):

    import torch

    from .model import V15_ARCHITECTURES, build_model, checkpoint_format_version, default_selection_metric

    from .policies import default_event_policy, normalize_event_policy

    from .decode import decoder_policy

    from .timing import model_hop_length, duration_frames

    torch.set_num_threads(1)

    config = dict(entry.get('model_config') or {})

    training = dict(entry.get('training_config') or {})

    event_policy = entry.get('event_policy')

    recorded_thresholds = None

    checkpoint = entry.get('checkpoint')

    saved = None

    checkpoint_metadata = {}

    if checkpoint:

        try:

            saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)

        except RuntimeError as error:

            if 'mmap' not in str(error):

                raise

            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)

        loaded_config = dict(saved.get('model_config') or {})

        if entry.get('frozen') and config != loaded_config:

            raise ValueError('Snapshot configuration differs from the benchmark report; select version defaults instead.')

        config = loaded_config

        training = dict(saved.get('training_config') or {})

        event_policy = saved.get('event_policy')

        checkpoint_metadata = {k: saved[k] for k in ('model_version', 'format_version', 'epoch',

            'checkpoint_role', 'min_note_seconds', 'selection_metric', 'selection_mode',

            'avgf_betas', 'sample_rate', 'hop_length', 'note_duration') if k in saved}

    if not config.get('architecture'):

        raise ValueError('No model configuration is recorded for this selection.')

    torch.manual_seed(0)

    model = build_model(config).cpu().eval()

    config = model.config

    version = model.model_version
    display_version = (saved or {}).get("model_version") or entry.get("version") or training.get("model_version") or version
    logfreq = model.architecture in V15_ARCHITECTURES
    linear_readout = getattr(model, 'linear_readout', False)

    if logfreq and entry.get('kind') == 'defaults' and not checkpoint:
        from .architecture_catalog import v15_training_defaults
        training = {**v15_training_defaults(version), **training}

    if version in ('12.10', '14', '14.1', '14.2', '14.3', '14.4', '14.5', '14.6') and entry.get('kind') == 'defaults' and not checkpoint and not training:

        # Document the new version's fresh-training policy, never infer it for

        # historical snapshots or checkpoints whose saved settings take priority.

        training = {'fixed_thresholds': [.5, .5, .5], 'freeze_thresholds': True}
        if version in ('14', '14.1', '14.2', '14.3', '14.4', '14.5', '14.6'):
            training.update(training_profile='v13.8.1', batch_size=16 if version in ('14.4', '14.5', '14.6') else 12 if version in ('14.2', '14.3', '14.4', '14.5', '14.6') else 6, accumulation_steps=1 if version in ('14.2', '14.3', '14.4', '14.5', '14.6') else 2,
                            augmentation_policy=dict(algorithm='clip_gain_db_v1', gain_db=[-12., 6.], peak_ceiling=.98))

    if version in ('14.2', '14.3', '14.4', '14.5', '14.6') and entry.get('kind') == 'defaults' and not checkpoint:
        training.setdefault('batch_size', 16 if version in ('14.4', '14.5', '14.6') else 12)
        training.setdefault('accumulation_steps', 1)
        training.setdefault('initialization', {'mode': 'random'})

    if version in ('14.3', '14.4', '14.5', '14.6') and entry.get('kind') == 'defaults' and not checkpoint:
        from .orthogonal import POLICY, default_orthogonal_weight
        training.setdefault('orthogonal_regularization', dict(policy=POLICY, weight=default_orthogonal_weight(model.architecture), layers='first_kernel3_per_task', reduction='sum_offdiagonal_squared_cosines_per_filter_then_mean_layers'))
    if version == '14.6' and entry.get('kind') == 'defaults' and not checkpoint:
        training.setdefault('selection_metric', 'note_f_avg')
        training.setdefault('lr_schedule', 'cosine')
        training.setdefault('lr_warmup_epochs', 5)
        training.setdefault('lr_min', 1e-5)
        training.setdefault('weight_decay', 1e-3)
        training.setdefault('weight_decay_policy', 'decoupled_2d_only')

    policy = (normalize_event_policy(event_policy) if event_policy is not None or checkpoint

              else default_event_policy(model.architecture))

    freeze = training.get('freeze_thresholds')

    if training.get('fixed_thresholds') is not None:

        freeze = True

    if freeze:

        model.threshold_module.requires_grad_(False)

    if saved is not None:

        state = {k.removeprefix('threshold_module.'): v for k, v in saved['model'].items()

                 if k.startswith('threshold_module.')}

        if state:

            model.threshold_module.load_state_dict(state)

            recorded_thresholds = model.learned_thresholds().summary()

        del saved

    elif training.get('fixed_thresholds') is not None:

        recorded_thresholds = dict(zip(('frame', 'onset', 'offset'), training['fixed_thresholds']))

    modules = dict(model.named_modules())

    calls = {}

    def shapes(value):

        if isinstance(value, torch.Tensor):

            return list(value.shape)

        if isinstance(value, (tuple, list)):

            return [shapes(v) for v in value]

        if isinstance(value, dict):

            return {k: shapes(v) for k, v in value.items()}

        return None

    def hook(name):

        def collect(module, args, result):

            row = calls.setdefault(name, {'input': shapes(args), 'output': shapes(result), 'calls': 0})

            row['calls'] += 1

        return collect

    handles = [module.register_forward_hook(hook(name)) for name, module in modules.items() if name]

    with torch.inference_mode():

        outputs = model(torch.zeros(1, 64000))

    for handle in handles:

        handle.remove()

    def location(obj):

        try:

            path = Path(inspect.getsourcefile(obj))

            return {'file': 'piano_ml/' + path.name, 'line': inspect.getsourcelines(obj)[1]}

        except (OSError, TypeError):

            return None

    layers = []

    for name, module in modules.items():

        if not name:

            continue

        settings = {}

        for key in ('in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dilation',

                    'groups', 'padding_mode', 'in_features', 'out_features', 'normalized_shape',

                    'eps', 'elementwise_affine', 'num_groups', 'num_channels', 'p', 'input_size',

                    'hidden_size', 'num_layers', 'bidirectional', 'batch_first', 'dropout',

                    'use_cudnn', 'n_fft', 'win_length', 'hop_length', 'power', 'center',

                    'pad_mode', 'pad', 'ceil_mode', 'normalized', 'onesided', 'scope', 'betas',
                    'n_mels', 'sample_rate', 'f_min', 'f_max', 'norm', 'mel_scale', 'n_stft'):

            if hasattr(module, key):

                value = getattr(module, key)

                if isinstance(value, (str, int, float, bool, tuple, list)) or value is None:

                    settings[key] = value

        if hasattr(module, 'bias'):

            settings['bias'] = module.bias is not None if isinstance(module.bias, torch.Tensor) or module.bias is None else module.bias

        kind = type(module).__name__

        if kind in ('ResidualTemporalCNN', 'IdentityResidualTemporalCNN', 'PlainTemporalCNN'):

            settings['equation'] = 'GELU(CNN(x))' if kind == 'PlainTemporalCNN' else 'GELU(x + CNN(x))'

        if kind == 'InputProjectedResidualTemporalCNN':
            settings['equation'] = 'GELU(CNN(x) + Conv1x1(x)); projected residual inside the first CNN block'
        if kind == 'NormalizedProjectedResidualTemporalCNN':
            settings['equation'] = 'GELU(CNN(x) + GroupNorm8(Conv1x1_nobias(x))); normalized projected residual inside the first CNN block'

        if kind == 'FourierAnalysisLayer':

            settings.update(equation='concat(cos(Wp x), sin(Wp x), GELU(Wa x + b))',

                periodic_features=module.periodic.out_features,

                aperiodic_features=module.aperiodic.out_features)

        parameters = [{'name': k, 'shape': list(v.shape), 'count': v.numel(),

                       'dtype': str(v.dtype), 'trainable': v.requires_grad}

                      for k, v in module.named_parameters(recurse=False)]

        layers.append(dict(id=name, type=kind, settings=settings, description=module.extra_repr(),

            parameters=parameters, direct_parameters=sum(p['count'] for p in parameters),

            buffers=[{'name':k, 'shape':list(v.shape), 'elements':v.numel(), 'dtype':str(v.dtype)}

                     for k,v in module.named_buffers(recurse=False)],

            subtree_parameters=sum(p.numel() for p in module.parameters()),

            source=location(type(module)) if type(module).__module__.startswith('piano_ml') else None,

            **calls.get(name, {'input': None, 'output': None, 'calls': 0})))

    layer_map = {row['id']: row for row in layers}

    nodes = []

    def add(key, parents=(), label=None, operation=None, shape=None):

        row = layer_map.get(key, {})

        descendants = [r for r in layers if r['id'].startswith(key + '.')]

        if not operation and any(r['type'] == 'ResidualTemporalCNN' for r in descendants):

            operation = 'Residual block: GELU(x + CNN(x))'

        if not operation and any(r['type'] == 'PlainTemporalCNN' for r in descendants):

            operation = 'Plain block: GELU(CNN(x)); no identity addition'

        nodes.append(dict(id=key, parents=list(parents), label=label or key.replace('_', ' '),

                          module=key if key in layer_map else None,

                          operation=operation or row.get('settings', {}).get('equation'),

                          shape=shape if shape is not None else row.get('output'),

                          parameters=row.get('subtree_parameters', 0)))

        return key

    add('audio', label='16 kHz mono audio - 4 seconds', shape=[1, 64000])

    spectra = []

    if logfreq:
        preprocessing, log_inputs = [], []
        log_scale = getattr(model, 'log_scale', 10.)
        for branch in ('short', 'long'):
            fft, bank = branch + '_stft', branch + '_scale'
            fft_size = modules[fft].n_fft
            pad_mode = getattr(modules[fft], 'pad_mode', 'constant')
            bands = config['freq_bins']
            add(fft, ['audio'], f'{branch.capitalize()} STFT · {fft_size} samples')
            add(bank, [fft], f'{bands} log-frequency bands',
                f'Float32 magnitude / {fft_size // 2}; unit-sum triangular filters from 27.5 to 8,000 Hz')
            log_inputs.append(add(branch + '_logfreq', [bank], f'{branch.capitalize()} log spectrum',
                                  f'log1p({log_scale:g} × filtered magnitude)', calls[bank]['output']))
            preprocessing.append(dict(module=fft, filterbank=bank, fft_size=fft_size,
                bins=fft_size // 2 + 1, freq_bins=bands, f_min=27.5, f_max=8000.,
                center_spacing='geometric', filter_normalization='unit column sum',
                log_compression=f'log1p({log_scale:g} * filtered)',
                sample_rate=16000, hop_length=model_hop_length(model), context_ms=fft_size / 16,
                frequency_resolution_hz=16000 / fft_size, amplitude_divisor=fft_size / 2,
                window='Hann', center=True, padding=pad_mode, dtype='float32'))
        add('fusion', log_inputs, 'Stack short + long spectra', 'Two channels on one log-frequency grid',
            calls['encoder']['input'][0] if 'encoder' in calls else calls['frame_residual']['input'][0])

    elif version in ('14', '14.2', '14.3', '14.4', '14.5', '14.6'):

        preprocessing = []
        log_inputs = []
        for branch in ('short', 'long'):
            fft, mel = branch + '_stft', branch + '_mel'
            module = modules[fft]
            bands = config[branch + '_mels']
            add(fft, ['audio'], f'{branch.capitalize()} STFT{module.n_fft} - magnitude')
            scaled = add(branch + '_scaled', [fft], 'Scale FFT magnitude',
                         f'magnitude / {module.n_fft / 2:g}; float32', calls[mel]['input'][0])
            add(mel, [scaled], f'{bands}-band Slaney mel filterbank')
            log_inputs.append(add(branch + '_logmel', [mel], f'{branch.capitalize()} log-mel',
                                  'log1p(10 * mel), transpose to batch/time/mel', [1, 201, bands]))
            preprocessing.append(dict(module=fft, mel_module=mel, fft_size=module.n_fft,
                bins=module.n_fft // 2 + 1, mel_bands=bands, context_ms=module.n_fft / 16,
                frequency_resolution_hz=16000 / module.n_fft, window='Hann', center=True,
                padding='constant', amplitude_divisor=module.n_fft / 2, sample_rate=16000,
                hop_length=model_hop_length(model), f_min=27.5, f_max=8000.,
                mel_scale='slaney', mel_norm='slaney', power=1.,
                transform='Slaney mel then log1p(10 * scaled magnitude)', dtype='float32'))
        add('fusion', log_inputs, 'Concatenate short + long log-mel',
            'concat(short, long) along feature axis; direct input to every task CNN; no learned frontend projection',
            [1, 201, 2 * config['feature_width']])

    elif version == '14.1':

        fft, mel = 'stft', 'mel'
        module = modules[fft]
        bands = config['mel_bands']
        add(fft, ['audio'], f'STFT{module.n_fft} - magnitude')
        scaled = add('scaled', [fft], 'Scale FFT magnitude',
                     f'magnitude / {module.n_fft / 2:g}; float32', calls[mel]['input'][0])
        add(mel, [scaled], f'{bands}-band Slaney mel filterbank')
        add('fusion', [mel], 'Log-mel - direct input to every task CNN',
            'log1p(10 * mel), transpose to batch/time/mel; one shared tensor; no concatenation or learned frontend projection',
            [1, 201, bands])
        preprocessing = [dict(module=fft, mel_module=mel, fft_size=module.n_fft,
            bins=module.n_fft // 2 + 1, mel_bands=bands, context_ms=module.n_fft / 16,
            frequency_resolution_hz=16000 / module.n_fft, window='Hann', center=True,
            padding='constant', amplitude_divisor=module.n_fft / 2, sample_rate=16000,
            hop_length=model_hop_length(model), f_min=27.5, f_max=8000.,
            mel_scale='slaney', mel_norm='slaney', power=1.,
            transform='Slaney mel then log1p(10 * scaled magnitude)', dtype='float32')]

    elif version == '13.8':

        add('stft', ['audio'], 'STFT4096 - scaled magnitude')

        add('mel', ['stft'], '512-band Slaney mel filterbank')

        add('fusion', ['mel'], 'Log-mel - direct CNN input', 'log1p(10 * mel); no learned projection', [1, 201, model.config['feature_width']])

        preprocessing = [dict(module='stft', fft_size=4096, bins=2049, context_ms=256,

            window='Hann', center=True, padding='constant', amplitude_divisor=2048,

            transform='Slaney mel then log1p(10 * magnitude)', dtype='float32')]

    else:

        if hasattr(model, 'stft'):

            frontends = [('stft', 'encoder')]

        elif hasattr(model, 'short_stft'):

            frontends = [('short_stft', 'short_encoder'), ('long_stft', 'long_encoder')]

        else:

            frontends = [('long_stft', 'long_encoder')]

        preprocessing = []

        for fft, encoder in frontends:

            module = modules[fft]

            add(fft, ['audio'], f'{fft.replace("_", " ")} - {module.n_fft} samples')

            log = add(fft + '_log', [fft], 'Magnitude scaling + log1p',

                      f'log1p(10 × magnitude / {module.n_fft / 2:g}); add CNN channel axis', calls[encoder]['input'])

            add(encoder, [log])

            spectra.append(encoder)

            preprocessing.append(dict(module=fft, fft_size=module.n_fft, bins=module.n_fft // 2 + 1,

                context_ms=module.n_fft / 16, frequency_resolution_hz=16000 / module.n_fft,

                window='Hann', center=True, padding='constant', amplitude_divisor=module.n_fft / 2,

                transform='log1p(10 × scaled magnitude)', dtype='float32'))

        if len(spectra) == 2:

            fuse_input = add('acoustic_concat', spectra, 'Concatenate acoustic features', 'concat along feature axis', calls['fusion']['input'])

        else:

            fuse_input = spectra[0]

        add('fusion', [fuse_input], 'Shared acoustic projection')

    def recurrent(local, temporal, norm):

        if linear_readout:
            path = temporal.removesuffix('_temporal').capitalize()
            return add(temporal, [local], f'{path} BiGRU', shape=calls[temporal]['output'][0])

        add(temporal, [local], temporal.replace('_', ' ') + ' - bidirectional')

        return add(norm, [temporal])

    def heads(frame, onset, offset, pedal):

        velocity_parent = onset if getattr(model, 'velocity_from_onset', False) else frame

        for name, parent in [('frame', frame), ('velocity', velocity_parent), ('onset', onset), ('offset', offset),

                             ('pedal', pedal), ('pedal_onset', pedal), ('pedal_offset', pedal)]:

            key = name + '_head'
            operation = None
            if linear_readout:
                layer = modules[key]
                operation = f'Linear · {layer.in_features} → {layer.out_features}'
            add(key, [parent], name.replace('_', ' ') + ' output', operation)

    def output_cnns(frame, onset, offset, pedal):

        parents = []

        for name, parent in [('frame', frame), ('onset', onset), ('offset', offset), ('pedal', pedal)]:

            key = name + '_cnn'

            parents.append(add(key, [parent]) if hasattr(model, key) else parent)

        heads(*parents)

    if version in ('12.2', '12.3', '12.10'):

        seq = recurrent('fusion', 'temporal', 'sequence_norm')

        frame = add('residual', [seq], 'Frame residual CNN stack')

        right = add('parallel_residual', ['fusion'], 'Parallel residual CNN')

        event_module = 'event_input_norm' if version == '12.10' else 'event_fan'

        joint_shape = calls[event_module]['input'][0] if version == '12.10' else calls[event_module]['input']

        joint = add('event_concat', [seq, right], 'Concatenate GRU + parallel CNN', 'concat along feature axis', joint_shape)

        event = add(event_module, [joint], 'Event input LayerNorm' if version == '12.10' else 'Event FAN stack')

        add('onset_cnn', [event]); add('offset_cnn', [event]); add('pedal_cnn', [event])

        heads(frame, 'onset_cnn', 'offset_cnn', 'pedal_cnn')

    elif version.startswith('12.'):

        left = add('pre_gru_residual', ['fusion'], 'Left residual CNN stack')

        seq = recurrent(left, 'temporal', 'sequence_norm')

        right = add('parallel_residual', ['fusion'], 'Right residual CNN')

        event = right

        if hasattr(model, 'event_fan'):

            event = add('event_fan', [right], 'Event FAN stack')

            if hasattr(model, 'event_skip'):

                skip = add('event_skip', [right], 'Projected FAN bypass')

                event = add('fan_add', [event, skip], 'Add FAN + projected bypass', 'FAN(R) + Linear(R)')

        joint = add('event_concat', [seq, event], 'Concatenate GRU + event features', 'concat along feature axis', calls['onset_head' if not hasattr(model, 'onset_cnn') else 'onset_cnn']['input'])

        output_cnns(seq, joint, joint, joint)

    elif version == '13':

        contexts = []

        for side, path in [('left', 'frame'), ('right', 'event')]:

            local = add(side + '_residual', ['fusion'])

            norm = recurrent(local, path + '_temporal', path + '_norm')

            contexts.append(add(path + '_concat', [norm, local], path + ' GRU + CNN bypass', 'concat normalized GRU with own raw CNN features'))

        output_cnns(contexts[0], contexts[1], contexts[1], contexts[1])

    else:

        independent = logfreq or version in ('13.7', '13.8', '14', '14.1', '14.2', '14.3', '14.4', '14.5', '14.6')

        four_grus = independent or version in ('13.4', '13.5', '13.6')

        bypass = version in ('13.1', '13.2')

        paths = ('frame', 'pedal', 'offset', 'onset') if independent else ('frame', 'duration', 'onset')

        if logfreq and 'encoder' in modules:
            # V16: one shared frequency-attention encoder, then a per-task key readout.
            locals_ = {}
            attention_width = config['cnn2d_channels'][2]
            node = add('encoder.freq_norm', ['fusion'], f'Band norm · {2 * config["freq_bins"]} bands',
                       'FP32 per-(channel, frequency-bin) BatchNorm1d across batch and time')
            for index, channels in enumerate(config['cnn2d_channels'][:2]):
                stage = f'encoder.stem.{index}'
                bands = calls[stage]['output'][2]
                node = add(stage, [node], f'Stem {index + 1} · {channels} channels',
                           'Two 3×3 residual convolutions; ' + ('keep all frequency bands' if index == 0 else f'average pool frequency to {bands} bands'))
            node = add('encoder.token_projection', [node], f'Frequency tokens · {bands} × {attention_width}',
                       'One token per frequency band per frame; linear projection plus learned band position')
            for index in range(config.get('attention_layers', 2)):
                node = add(f'encoder.frequency_attention.{index}', [node], f'Frequency self-attention {index + 1}',
                           f'{config.get("attention_heads", 4)} heads across the {bands} bands of each frame; pre-norm Transformer layer')
            node = add('encoder.frequency_norm', [node], 'Frequency LayerNorm')
            node = add('encoder.key_output', [node], f'88 key queries · cross-attention',
                       'Each learned key query attends over the frequency tokens with a per-head harmonic prior (fundamental and partials 2–8, soft floor, one open head) plus a learned zero-initialised delta')
            keys = add('encoder.key_feedforward', [node], f'Key tokens · 88 × {attention_width}',
                       'Residual feed-forward per key; also a mean-pooled frequency summary per frame')
            for path in paths:
                stack = path + '_residual'
                key_width = config['cnn2d_channels'][3]
                projected = add(stack + '.key_projection', [keys], f'{path.capitalize()} key readout · {attention_width} → {key_width} per key')
                inputs, outputs_width = modules[stack + '.projection.0'].in_features, modules[stack + '.projection.0'].out_features
                locals_[path] = add(stack + '.projection', [projected], f'{path.capitalize()} projection · {inputs} → {outputs_width}',
                                    'Flatten 88 key readouts + frequency summary; linear, LayerNorm, GELU, dropout')
            if 'transient' in modules:
                # V16.1: onset/velocity transient stem on [short spectrum, its frame difference].
                node = add('transient.freq_norm', ['fusion'], 'Transient input · short + Δshort · band norm',
                           'Short (2048) log spectrum and its frame-to-frame difference (frame 0 = 0); per-band BatchNorm')
                for index in range(2):
                    stage = f'transient.blocks.{index}'
                    bands = calls[stage]['output'][2]
                    node = add(stage, [node], f'Transient block {index + 1} · {calls[stage]["output"][1]} channels',
                               f'Two 3×3 residual convolutions; average pool frequency to {bands} bands')
                node = add('transient.squeeze', [node], f'Transient squeeze · 1×1 conv → {modules["transient.squeeze"].out_channels} channels')
                fused = add('transient.fusion', [node], f'Transient fusion · {modules["transient.fusion.3"].in_features} → {modules["transient.fusion.3"].out_features}',
                            'LayerNorm, GELU, dropout, zero-initialised Linear; added to the onset projection before the onset BiGRU')
                locals_['onset'] = add('onset_transient_sum', [locals_['onset'], fused], 'Onset input = key readout + transient',
                                       'Elementwise sum; only the onset/velocity branch sees the transient stem')
        elif logfreq:
            locals_ = {}
            for path in paths:
                stack = path + '_residual'
                local = 'fusion'
                if hasattr(modules[stack], 'freq_norm'):
                    norm_stage = f'{stack}.freq_norm'
                    local = add(norm_stage, [local], f'{path.capitalize()} band norm · {2 * config["freq_bins"]} bands',
                                'FP32 per-(channel, frequency-bin) BatchNorm1d across batch and time; learnable scale and shift')
                for index, channels in enumerate(config['cnn2d_channels']):
                    stage = f'{stack}.stages.{index}'
                    bands = calls[stage]['output'][2]
                    local = add(stage, [local], f'{path.capitalize()} {index + 1} · {channels} channels',
                                f'Two 3×3 residual convolutions; average pool frequency to {bands} bands')
                projection = stack + '.projection'
                inputs, outputs_width = modules[projection + '.0'].in_features, modules[projection + '.0'].out_features
                locals_[path] = add(projection, [local], f'{path.capitalize()} projection · {inputs} → {outputs_width}',
                                    'Flatten channels and ordered frequency bands per frame; linear, LayerNorm, GELU, dropout')
        elif version in ('14', '14.1', '14.2', '14.3', '14.4', '14.5', '14.6'):
            locals_ = {}
            width = config['feature_width']
            task_width = config.get('task_width', width)
            for path in paths:
                stack = path + '_residual'
                first = stack + '.0'
                main = add(first + '.convolution', ['fusion'], f'{path} main CNN - {2 * width} to {config.get("cnn_hidden_width", 2 * width)} to {task_width}',
                           'Conv k3, GroupNorm, GELU, dropout; Conv k3, GroupNorm, dropout')
                if version == '14.5':
                    skip = add(first + '.identity', ['fusion'], path + ' identity shortcut',
                               f'Unchanged {task_width}-feature input; no parameters, projection, normalization or dropout',
                               [1, 201, task_width])
                    local = add(first, [main, skip], path + ' residual addition',
                                'GELU(transpose main CNN from [batch, features, time] to [batch, time, features] + original input)')
                elif version == '14.6':
                    skip = add(first + '.skip', ['fusion'], path + ' normalized projected residual',
                               f'Conv1d kernel 1 without bias -> GroupNorm8; {2 * width} to {width}; inside the first CNN block')
                    local = add(first, [main, skip], path + ' residual addition',
                                'GELU(main CNN + GroupNorm8(Conv1x1_nobias(x)))')
                else:
                    skip = add(first + '.skip', ['fusion'], path + ' projected residual',
                               f'Conv1d kernel 1 with bias; {2 * width} to {width}; inside the first CNN block')
                    local = add(first, [main, skip], path + ' residual addition', 'GELU(main CNN + projected skip)')
                for index in range(1, config['residual_blocks']):
                    local = add(stack + '.' + str(index), [local], path + ' residual block ' + str(index + 1),
                                f'GELU(x + CNN(x)); {task_width}-wide identity residual')
                locals_[path] = add(stack, [local], path + ' CNN output', 'Task CNN stack output; no bypass around GRU')
        else:
            locals_ = {path: add(path + '_residual', ['fusion'], path + (' plain CNN stack' if version == '13.6' else ' residual CNN stack')) for path in paths}

        contexts = {}

        for path in ('frame', 'pedal', 'offset', 'onset'):

            owner = path if independent or path in ('frame', 'onset') else 'duration'

            recurrent_owner = path if four_grus else owner

            if recurrent_owner not in contexts:

                norm = recurrent(locals_[owner], recurrent_owner + '_temporal', recurrent_owner + '_norm')

                if bypass:

                    norm = add(recurrent_owner + '_concat', [norm, locals_[owner]], recurrent_owner + ' GRU + CNN bypass', 'concat normalized GRU with own raw CNN features')

                contexts[recurrent_owner] = norm

            contexts[path + '_output'] = contexts[recurrent_owner]

        output_cnns(*[contexts[p + '_output'] for p in ('frame', 'onset', 'offset', 'pedal')])

    decoding_inputs = [h + '_head' for h in outputs]
    if logfreq or version in ('14.2', '14.3', '14.4', '14.5', '14.6'):
        has_onset_refine = hasattr(model, 'onset_refine_temporal')
        raw_heads = ('frame_head', 'offset_head', 'onset_head') if has_onset_refine else ('frame_head', 'offset_head')
        for node in nodes:
            if node['id'] in raw_heads:
                node['label'] = 'Raw ' + node['id'].removesuffix('_head') + ' logits'
        raw_frame = add('raw_frame_probability', ['frame_head'], 'Raw frame probabilities',
                        'sigmoid(raw frame logits); live own-task gradient', [1, 201, 88])
        frame_cue = add('offset_frame_cue', [raw_frame], 'Frame cue for offset correction',
                        'detach(raw frame probabilities); cross-task gradient stopped', [1, 201, 88])
        if has_onset_refine:
            raw_onset = add('raw_onset_probability', ['onset_head'], 'Raw onset probabilities',
                            'sigmoid(raw onset logits); live own-task gradient', [1, 201, 88])
            velocity_cue = add('velocity_cue', ['velocity_head'], 'Velocity cue for onset correction',
                               'detach(sigmoid(velocity logits)); cross-task gradient stopped', [1, 201, 88])
            onset_input = add('onset_refine_input', [raw_onset, velocity_cue], 'Onset coordination input',
                              'concat(live raw onset88, sqrt(raw onset88 + 1e-6) * detached velocity88)', [1, 201, 176])
            onset_context = add('onset_refine_temporal', [onset_input], 'Onset coordination BiGRU',
                                'One independent bidirectional GRU over onset + velocity cues')
            onset_norm = add('onset_refine_norm', [onset_context], 'Onset coordination LayerNorm')
            onset_context = add('onset_refine_dropout', [onset_norm], 'Onset coordination dropout')
            add('onset_refine_head', [onset_context], 'Onset logit correction',
                'Linear to 88; weight and bias initialized to zero')
            final_onset = add('corrected_onset', ['onset_head', 'onset_refine_head'],
                              'Final onset logits', 'raw onset logits + learned correction', [1, 201, 88])
            onset_cue = add('onset_cue', [final_onset], 'Corrected onset cue',
                            'detach(sigmoid(corrected onset logits)); cross-task gradient stopped', [1, 201, 88])
        else:
            final_onset = 'onset_head'
            onset_cue = add('onset_cue', ['onset_head'], 'Onset cue',
                            'detach(sigmoid(onset logits)); cross-task gradient stopped', [1, 201, 88])
        pedal_cue = add('pedal_cues', ['pedal_head', 'pedal_onset_head', 'pedal_offset_head'],
                        'Pedal activity / down / up cues',
                        'concat detached sigmoid pedal probabilities; no hard sustain extension', [1, 201, 3])
        offset_features = 'offset_temporal' if linear_readout else 'offset_cnn'
        offset_shape = (calls['offset_refine_head']['input'][0] if linear_readout
                        else [1, 201, config['head_width'] + 179])
        offset_input = add('offset_refine_input', [offset_features, frame_cue, onset_cue, pedal_cue],
                           'Offset correction input',
                           'concat(live offset features, detached frame88, onset88, pedal3)',
                           offset_shape)
        if not linear_readout:
            offset_input = add('offset_refine_cnn', [offset_input], 'Offset correction CNN',
                'Conv k3/pad1 → GroupNorm8 → GELU → dropout; transpose around temporal convolution')
        offset_operation = (f"Linear · {modules['offset_refine_head'].in_features} → 88; initialized at zero"
                            if linear_readout else 'Linear to 88; weight and bias initialized to zero')
        add('offset_refine_head', [offset_input], 'Offset logit correction', offset_operation)
        final_offset = add('corrected_offset', ['offset_head', 'offset_refine_head'],
                           'Final offset logits', 'raw offset logits + learned correction', [1, 201, 88])
        offset_cue = add('corrected_offset_cue', [final_offset], 'Corrected offset cue',
                        'detach(sigmoid(corrected offset logits)); cross-task gradient stopped', [1, 201, 88])
        frame_input = add('frame_refine_input', [raw_frame, onset_cue, offset_cue, pedal_cue],
                          'Frame coordination input',
                          'concat(live raw frame88, detached onset88, corrected offset88, pedal3)', [1, 201, 267])
        frame_output_shape = calls['frame_refine_temporal']['output'][0] if linear_readout else None
        frame_context = add('frame_refine_temporal', [frame_input], 'Frame coordination BiGRU',
            'One independent bidirectional GRU; full provided-audio context', frame_output_shape)
        if not linear_readout:
            frame_norm = add('frame_refine_norm', [frame_context], 'Frame coordination LayerNorm')
            frame_context = add('frame_refine_dropout', [frame_norm], 'Frame coordination dropout')
        frame_operation = (f"Linear · {modules['frame_refine_head'].in_features} → 88; initialized at zero"
                           if linear_readout else 'Linear to 88; weight and bias initialized to zero')
        add('frame_refine_head', [frame_context], 'Frame logit correction', frame_operation)
        final_frame = add('corrected_frame', ['frame_head', 'frame_refine_head'],
                          'Final frame logits', 'raw frame logits + learned correction', [1, 201, 88])
        decoding_inputs = [final_frame if h == 'frame' else final_offset if h == 'offset' else final_onset if h == 'onset' else h + '_head' for h in outputs]

    add('threshold_module', label='Three global note thresholds')

    add('decoding', decoding_inputs + ['threshold_module'], 'Sigmoid → note/pedal decoding',

        'Combine completed probability timeline; sustain-aware notes, velocity, pedal intervals')

    seen, components = set(), []

    for name, module in model.named_children():

        params = [p for p in module.parameters() if id(p) not in seen]

        seen.update(id(p) for p in params)

        count = sum(p.numel() for p in params)

        if count:

            components.append({'name': name, 'parameters': count})

    total = sum(p.numel() for p in model.parameters())

    threshold_count = sum(p.numel() for p in model.threshold_module.parameters())

    return dict(version=display_version, architecture=model.architecture, format_version=checkpoint_format_version(model.architecture),

        config=config, total_parameters=total, recognizer_parameters=total-threshold_count,

        threshold_parameters=threshold_count, configured_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),

        buffer_elements=sum(b.numel() for b in model.buffers()), checkpoint_metadata=checkpoint_metadata,

        recorded_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad) if freeze is not None else None,

        components=components, layers=layers, graph=nodes, preprocessing=preprocessing,

        sample_rate=16000, hop_length=model_hop_length(model), interval_ms=model_hop_length(model)/16,

        input_shape=[1, 64000], output_shapes=shapes(outputs), inspection_device='cpu', inspection_dtype='float32',

        event_policy=policy, decoder_policy=decoder_policy(policy['decoder_profile'], model_hop_length(model)),

        note_duration=config.get('note_duration'), thresholds=recorded_thresholds,

        threshold_policy='fixed' if freeze else 'learned' if freeze is not None else 'Not recorded; CLI defaults allow learned thresholds',

        training_config=training, initialization=training.get('initialization') or entry.get('initialization'),
        selection_metric=(checkpoint_metadata.get('selection_metric') or training.get('selection_metric')
                          or default_selection_metric(model.architecture, display_version)),
        selection_betas=([0, 1, 2, 3, 4] if (checkpoint_metadata.get('selection_metric') or training.get('selection_metric')
                         or default_selection_metric(model.architecture, display_version)) == 'note_f_avg' else [1, 2, 3, 4, 5]),

        loss_definitions={'frame':'Positive-weighted BCE with logits', 'onset_offset': 'Target-weighted soft BCE' if policy['event_target_mode']=='triangular' else 'Positive-class-weighted BCE',

            **({'orthogonal': f'{training.get("orthogonal_regularization", {}).get("weight", .002):g} × normalized off-diagonal filter penalty on the second 3×3 convolution of stage one in each task, once per optimizer update'} if logfreq else {}),

            'release':'Frame release consistency, multiplied by release_loss_weight', 'velocity':'Onset-masked sigmoid MSE × 0.5',

            'pedal': ('0.2 * activity BCE (positive weight 2) + 0.2 * target-weighted soft pedal-onset/offset BCE'
                      if policy.get('pedal_event_target_mode') == 'triangular'
                      else '0.2 * activity BCE (positive weight 2) + 0.2 * pedal-onset BCE + 0.2 * pedal-offset BCE (event positive weight)'),

            'threshold':'Separate detached-recognizer soft pitch F1–F5 objective; disabled when frozen',

            **({'orthogonal':f'Training only: {training.get("orthogonal_regularization", {}).get("weight", .004 if version == "14.6" else .006 if version == "14.5" else .003 if version == "14.4" else .001):g} times mean across four first task convolutions of summed off-diagonal squared normalized-filter dot products / output filters; no cross-task constraint; once per optimizer update; logged separately'} if version in ('14.3', '14.4', '14.5', '14.6') else {}),
            'logging':'Unweighted element-averaged frame BCE; detached component diagnostics'},

        source={'definition':location(type(model)), 'forward':location(model.forward)},

        timing_notes={'training_window_seconds': 6 if str(display_version) in ('15.3', '16', '16.1') else 4, 'offline_context':'Bidirectional GRUs use both earlier and later frames in each calculation.',

            'release_persistence_frames':config.get('release_frames',3), 'minimum_note_seconds': checkpoint_metadata.get('min_note_seconds', training.get('min_note_seconds', .02 if str(display_version) in ('15.3', '16', '16.1') else .04)),

            'release_persistence_ms':config.get('release_frames',3)*model_hop_length(model)/16,

            'note_peak_separation_frames':duration_frames(40,model_hop_length(model)),

            'frame_support_relative_ms':[-20,40],

            'pedal_and_frame_only_fallback_median_kernel_frames':2*duration_frames(20,model_hop_length(model))+1,

            'release_loss_dilation_kernel':2*duration_frames(40,model_hop_length(model))+1,

            'pedal_activity_onset_offset_thresholds':[.5,.3,.2],

            'pedal_release_fallback_frames':max(2,round(1600/model_hop_length(model))),

            'event_timing_refinement_ms':model_hop_length(model)/32 if policy['decoder_profile']=='triangular_peaks_v1' else 0,

            'sustain':'Note ends are extended through pedal holds, capped by the next same-pitch strike; playback avoids applying sustain twice.'})

if __name__ == '__main__':

    try:

        request = json.loads(sys.stdin.read(2_000_001))

        print(json.dumps(inspect_architecture(request), allow_nan=False))

    except Exception as error:

        print(json.dumps({'error': f'{type(error).__name__}: {error}'}))

        raise SystemExit(1)

