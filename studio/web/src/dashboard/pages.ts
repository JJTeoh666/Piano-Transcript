// Page markup for the dashboard sections (from piano_ml/web_static/*.html, without the old header and links).

// The scripts look elements up by these ids.

export const TRAINING_HTML = `<div class="heading"><div><h1>How the models learn</h1><p>Compare every recorded version from V12.2 onward. Completed epochs update automatically.</p></div><div class="heading-side"><p id="connection" class="connection" role="status">Connecting to local logs…</p><button id="refresh">Refresh now</button></div></div>
<nav aria-label="Training room"><button id="historyTab" aria-pressed="true">Training history</button><button id="benchmarkTab" aria-pressed="false">Full-recording benchmarks</button></nav>
<div id="warnings" role="status"></div><div id="historyView" class="workspace">
<aside><div class="row"><h2>Models & runs</h2><button id="selectAll">All</button><button id="selectNone">None</button></div><div id="models"></div><p id="missingHint" class="hint">V12.8 has no recorded history yet. New versions appear automatically.</p></aside>
<section class="analysis"><div class="controls">
<label>Metric<select id="metric"><option value="frame_bce">Validation frame BCE</option><option value="loss">Logged validation loss</option><option value="avgf_loss">Validation AvgF loss</option><option value="onset_f1">Onset F1</option><option value="note_f1">Note F1, including offsets</option><option value="timing.onset.mae_ms">Onset error, ms</option><option value="timing.offset.mae_ms">Offset error, ms</option><option value="timing.duration.bias_ms">Duration bias, ms</option><option value="pedal_metrics.activity.f1">Pedal activity F1</option><option value="pedal_metrics.down.f1">Pedal-down F1</option><option value="pedal_metrics.up.f1">Pedal-up F1</option><option value="head_losses.onset">Onset BCE</option><option value="head_losses.offset">Offset BCE</option><option value="head_losses.velocity">Velocity MSE</option><option value="loss_components.release">Weighted release loss</option><option value="head_losses.pedal">Pedal BCE</option><option value="head_losses.pedal_onset">Pedal onset BCE</option><option value="head_losses.pedal_offset">Pedal offset BCE</option><option value="loss_components.frame">Weighted frame loss</option><option value="loss_components.onset">Weighted onset loss</option><option value="loss_components.offset">Weighted offset loss</option><option value="loss_components.velocity">Weighted velocity loss</option><option value="loss_components.pedal">Weighted pedal loss</option><option value="timing.onset.median_absolute_ms">Onset median error, ms</option><option value="timing.onset.p90_absolute_ms">Onset 90th percentile error, ms</option><option value="timing.offset.median_absolute_ms">Offset median error, ms</option><option value="timing.offset.p90_absolute_ms">Offset 90th percentile error, ms</option><option value="timing.duration.median_absolute_ms">Duration median error, ms</option><option value="timing.duration.p90_absolute_ms">Duration 90th percentile error, ms</option></select></label>
<label>Horizontal axis<select id="axis"><option value="epoch">Epoch</option><option value="hours">Logged hours</option><option value="updates">Optimizer updates</option></select></label>
<label>From epoch<input id="from" type="number" min="0" value="0"></label><label>Through epoch<input id="through" type="number" min="1" placeholder="Latest"></label>
<label class="check"><input id="smooth" type="checkbox" checked>EMA trend, span 5</label><label class="check"><input id="separate" type="checkbox" checked>Separate AvgF target policies</label></div>
<p id="metricHelp" class="hint"></p><div id="charts"></div><p id="hover" aria-live="polite">Hover over a curve to inspect its raw value.</p>
<div class="exports"><button id="csv">Export CSV</button><button id="json">Export JSON</button><button id="png">Export chart PNG</button></div>
<div class="table-scroll"><table><caption>Selected runs — scores follow the epoch range; click a heading to sort</caption><thead><tr><th><button data-sort="name">Run</button></th><th><button data-sort="epoch">Run epoch</button></th><th><button data-sort="latest">Latest score in range</button></th><th><button data-sort="best">Best score in range</button></th><th>Best epoch</th><th>LR</th><th>Logged hours</th><th>Threshold policy</th><th>Log updated</th></tr></thead><tbody id="summary"></tbody></table></div>
<details><summary>What these comparisons can tell you</summary><p>Validation frame BCE counts every frame/key equally. Logged validation loss averages batch means. AvgF is a soft frame/onset/offset score, not decoded-note F1. Event targets changed at V12.3. Different data, seeds, thresholds and training budgets prevent a controlled architecture ranking. Timing and pedal diagnostics appear from the next completed epoch after training is restarted with the updated program. An old or quiet log does not prove training has finished.</p><p>Raw markers identify the best recorded value; smoothing never chooses a checkpoint. Duration bias is judged by its distance from zero. Missing metrics remain “Not recorded.” Times are shown in Malaysia time.</p></details>
</section></div><section id="benchmarkView" hidden><h2>Complete recordings, common evaluation settings</h2><p>These reports are separate from training-window metrics. Refreshing this page does not run models or tune thresholds.</p><div id="benchmarks"></div></section>
<p class="dash-footer">Local files only · Refreshes every five seconds while this page is open</p>`;

export const MODELS_HTML = `<div class="heading"><div><h1>Inside each model</h1><p>Select a version or a saved configuration to trace its signal paths, layers and parameters.</p></div><div class="heading-side"><p id="modelConnection" class="connection" role="status">Reading local model catalog…</p><button id="refreshCatalog">Refresh models</button></div></div>

<div class="architecture-workspace"><aside class="model-sidebar"><label for="modelSearch">Find a model or run</label><input type="search" id="modelSearch" placeholder="Version, run or architecture"><div id="catalogList"></div></aside>
<section id="modelContent" tabindex="-1" class="model-content"><p id="modelStatus" role="status" class="empty">Choose a model to inspect.</p><div id="modelDetails" hidden>
<div id="modelHeading"></div><div id="modelFacts" class="model-facts"></div>
<section aria-label="Signal flow"><div class="diagram-toolbar"><h2>Signal flow</h2><button id="zoomOut" aria-label="Zoom diagram out">−</button><button id="zoomIn" aria-label="Zoom diagram in">+</button><button id="fitDiagram">Fit width</button><button id="resetDiagram">100%</button></div><p class="hint">Follow each branch vertically. Select a stage to highlight its signal path and inspect exact layers. Zoom or scroll for details; every connection is retained.</p><div class="flow-legend" aria-label="Signal path colors"><span class="branch-frame"><i aria-hidden="true"></i>Frame / velocity</span><span class="branch-pedal"><i aria-hidden="true"></i>Pedal</span><span class="branch-offset"><i aria-hidden="true"></i>Offset</span><span class="branch-onset"><i aria-hidden="true"></i>Onset</span><span class="branch-shared"><i aria-hidden="true"></i>Shared / dashed threshold input</span></div><div id="diagramScroll" class="diagram-scroll"><svg id="architectureDiagram" role="img" aria-label="Selected model signal flow"></svg></div><div id="stageDetails" class="stage-details" role="region" aria-label="Selected stage details"></div></section>
<section class="detail-section"><h2>Preprocessing and timing</h2><div id="preprocessingDetails"></div></section>
<section class="detail-section"><h2>Parameter breakdown</h2><div id="parameterDetails"></div></section>
<section class="detail-section"><div class="layer-toolbar"><h2>Every layer</h2><label>Find a layer<input type="search" id="layerSearch" placeholder="Conv1d, GRU, onset…"></label><button id="expandAll">Expand all</button><button id="collapseAll">Collapse all</button></div><p class="hint">Shapes use one synthetic four-second input, in evaluation mode on the CPU. Direct parameter counts exclude children; component totals count each shared weight once.</p><div id="layerList"></div></section>
<section class="detail-section"><h2>Targets, losses and decoding</h2><div id="policyDetails"></div></section>
<section class="detail-section"><h2>Saved settings and source</h2><div id="savedDetails"></div><button id="architectureJSON">Export architecture JSON</button></section>
</div></section></div>
<p class="dash-footer">Local model documentation · CPU-only inspection when selected · No training or audio analysis</p>`;

export const COLAB_HTML = `<div class="heading">
      <div>
        <h1>Colab commands</h1>
        <p>Find a model version and copy its notebook cells.</p>
      </div>
      <a class="nav-link" id="colab-archive" target="_blank" rel="noopener" hidden>Code archive on Drive</a>
    </div>
    
    <div class="colab-workspace">
      <aside class="colab-versions">
        <label for="version-lookup">Model version</label>
        <input id="version-lookup" type="search" placeholder="e.g. V16" spellcheck="false"
               autocomplete="off" maxlength="48" aria-controls="version-options colab-recipe" disabled>
        <h2>Available versions</h2>
        <div id="version-options" class="version-options" role="group" aria-label="Available versions"></div>
      </aside>
      <div class="colab-results">
        <p class="colab-message" id="colab-message" role="status">Loading commands…</p>
        <section id="colab-recipe" aria-labelledby="recipe-title" hidden>
          <h2 id="recipe-title" aria-live="polite"></h2>
          <p id="recipe-note" class="colab-note" hidden></p>
          <div class="cell-toolbar">
            <div id="cell-options" class="cell-options" role="group" aria-label="Notebook cells"></div>
            <button type="button" id="copy-cell" class="copy-cell" aria-describedby="copy-status">Copy cell</button>
          </div>
          <p id="cell-note" class="colab-note" hidden></p>
          <textarea id="colab-code" class="colab-code" aria-label="Selected Colab cell"
                    spellcheck="false" readonly></textarea>
          <p id="copy-status" class="copy-status" role="status"></p>
        </section>
        <details id="colab-setup" class="colab-setup" hidden>
          <summary>Colab setup</summary>
          <p class="colab-note">Select a GPU runtime and paste each setup block into its own cell.</p>
          <div id="setup-cells"></div>
        </details>
      </div>
    </div>`;
