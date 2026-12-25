"""Temporary: measure which way macOS scrolls a real Chromium page."""
import faulthandler, subprocess, sys, time
faulthandler.enable()
def act(*a):
    r = subprocess.run([sys.executable, "-u", ".probe/act.py", *map(str, a)], capture_output=True, text=True, timeout=60)
    return r.returncode, (r.stdout + r.stderr[-1500:]).rstrip()
print("natural scrolling:", subprocess.run(["defaults","read","-g","com.apple.swipescrolldirection"],capture_output=True,text=True))
print("info", *act("info", 0, 0), flush=True)
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(headless=False, args=["--window-position=0,30","--window-size=900,650"])
    pg = b.new_page(no_viewport=True)
    pg.set_content("<body style='margin:0;width:40000px;height:40000px'><script>window.ev=[];addEventListener('wheel',e=>ev.push([e.deltaX,e.deltaY]),{passive:true})</script>")
    pg.bring_to_front(); time.sleep(2)
    cases = [("raw",3,0),("raw",-3,0),("raw",0,3),("raw",0,-3)]
    cases += [("lib",n,0) for n in (3,-3,13,-13,-10)] + [("fix",n,0) for n in (300,-300,1300,-1300,-1000)]
    for c in cases:
        pg.evaluate("ev.length=0;scrollTo(20000,20000)"); time.sleep(.3)
        rc, out = act(*c); time.sleep(1)
        x,y,ev = pg.evaluate("[scrollX-20000,scrollY-20000,ev]")
        print("CASE", c, "exit", rc, "moved x", x, "y", y, "wheel", ev, "\n" + out if out else "", flush=True)
    b.close()
