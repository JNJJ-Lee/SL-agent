"""Launch FITS import and human correction together; opening UI calls no LLM."""
from pathlib import Path
import argparse,os,queue,sys,threading

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8768)
    p.add_argument('--human-port',type=int,default=8769)
    p.add_argument('--no-browser',action='store_true')
    args=p.parse_args()
    if any(not 0<=v<=65535 for v in (args.port,args.human_port)):p.error('Invalid port')
    if args.port and args.port==args.human_port:p.error('Import and correction ports must differ')
    from experiments.hybrid_line_b.portable_runtime import initialize_preview,validate_release_sources
    validate_release_sources(ROOT)
    os.environ['LENSAGENT_LLM_CONFIG_DIR']=str(ROOT/'.lensagent_llm')
    from experiments.hybrid_line_b import human_ui,manual_batch_ui
    startup=queue.Queue()
    def background():
        try:human_ui.serve(ROOT,args.human_port,ready=lambda port:startup.put(('ready',port)))
        except Exception as exc:startup.put(('error',exc))
    worker=threading.Thread(target=background,daemon=True);worker.start()
    kind,value=startup.get(timeout=15)
    if kind=='error':raise RuntimeError('Human editor could not start: '+str(value))
    os.environ['LENSAGENT_HUMAN_UI_PORT']=str(value)
    print('Ready: import your own FITS, then open Human correction from its result. No model called by startup.',flush=True)
    def import_ready(port):
        os.environ['LENSAGENT_IMPORT_UI_PORT']=str(port)
        initialize_preview(ROOT)
    manual_batch_ui.serve(ROOT,args.port,not args.no_browser,ready=import_ready)


if __name__=='__main__':main()
