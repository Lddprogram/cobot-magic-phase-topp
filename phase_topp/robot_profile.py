"""Load the phase-aware broker into the right-arm executor."""
import os
import upstream_client as executor
from phase_broker import broker_class
executor.CHECKPOINT = os.environ.get('COBOT_CHECKPOINT_ID', executor.CHECKPOINT)
original_install=executor.install_vendor
original_run=executor.run
audit_path=None
def install(root=executor.ROOT):
    lock=original_install(root)
    import openpi_client.action_chunk_broker as module
    if not getattr(module.ActionChunkBroker,'_phase_adapter',False):
        adapted=broker_class(module.ActionChunkBroker,audit_path)
        adapted._phase_adapter=True
        module.ActionChunkBroker=adapted
    return lock
def run(args,**kwargs):
    global audit_path
    audit_path=str(__import__('pathlib').Path(args.output_dir)/'phase-decisions.jsonl')
    return original_run(args,**kwargs)
executor.install_vendor=install
executor.run=run
if __name__=='__main__':raise SystemExit(executor.main())
