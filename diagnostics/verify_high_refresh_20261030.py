import json,math
from pathlib import Path
from collections import Counter
import torch
from torch.utils.data import DataLoader
from piano_ml.data import MaestroWindows,load_records
from piano_ml.middle_data import _verified_file
from piano_ml.model import V135_ARCHITECTURE
from piano_ml.policies import default_event_policy,target_policy_options

def main():
 root=Path("data/maestro"); before=json.loads(Path("diagnostics/high-refresh-before-2026-10-30.json").read_text()); plan=json.loads((root/"high-refresh-plan.json").read_text()); assert plan["status"]=="complete"
 files=[f for row in plan["new_records"] for f in row["files"]]
 for f in files: assert _verified_file(root/f["path"],f),f["path"]
 for name,stats in before["protected_validation_test_stats"].items():
  st=(root/name).stat(); assert [st.st_size,st.st_mtime_ns]==stats,name
 records={s:load_records(root,s) for s in ("train","validation","test")}
 active={r["audio_filename"] for r in records["train"]}; new={r["audio_filename"] for r in plan["new_records"]}; retired={r["audio_filename"] for r in plan["retired_records"]}
 assert new<=active and not retired & active
 assert all((root/row[k]).exists() for row in plan["retired_records"] for k in ("audio_filename","midi_filename"))
 ds=MaestroWindows(root,"train",4,32,random_windows=True,multi_target=True,note_duration="sustain_extended",pedal_events=True,**target_policy_options(default_event_policy(V135_ARCHITECTURE)))
 loader=DataLoader(ds,batch_size=12,shuffle=True)
 counts=Counter(); seen=[]; sizes=[]
 for batch in loader.batch_sampler:
  seen.extend(batch);sizes.append(len(batch)); counts.update(ds.records[i//32]["audio_filename"] for i in batch)
 assert len(seen)==len(ds)==len(set(seen)); assert len(counts)==len(active); assert set(counts.values())=={32}; assert not loader.drop_last
 for i,row in enumerate(ds.records):
  if row["audio_filename"] in new:
   wave,target=ds[i*32]
   assert len(wave)==64000
   assert set(target)>={"frame","onset","offset","velocity","pedal","pedal_onset","pedal_offset"}
   assert all(target[k].shape[0]==201 for k in ("frame","onset","offset","velocity","pedal","pedal_onset","pedal_offset"))
 report={"date":"2026-10-30","status":"verified","downloaded_new_bytes":plan["downloaded_new_bytes"],"retired_bytes":plan["retired_bytes"],"new_recordings":len(new),"retired_recordings":len(retired),"split_counts":{s:len(r) for s,r in records.items()},"high_note_range":[68,108],"high_events_before":plan["high_events_before"],"high_events_after":plan["high_events_after"],"high_event_increase_percent":100*(plan["high_events_after"]/plan["high_events_before"]-1),"new_files_size_crc_verified":len(files),"new_pairs_with_successful_target_load":len(new),"validation_test_unchanged":True,"inactive_backups_preserved":True,"coverage":{"recordings":len(counts),"clips_per_recording":32,"windows_per_epoch":len(ds),"batch_size":12,"batches_and_optimizer_updates_at_accumulation_1":len(sizes),"final_batch_size":sizes[-1],"all_indices_seen_once":True,"pitch_focused_sampling":False,"full_audio_timeline_coverage":False,"per_recording_counts":dict(counts)},"training_hours":sum(float(r["duration"]) for r in records["train"])/3600,"plan":plan}
 Path("diagnostics/high-training-refresh-2026-10-30.json").write_text(json.dumps(report,indent=2)+"\n")
 print(json.dumps({k:v for k,v in report.items() if k not in ("plan","coverage")},indent=2)); print({k:v for k,v in report["coverage"].items() if k!="per_recording_counts"})
if __name__=="__main__": main()
