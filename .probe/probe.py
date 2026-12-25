"""Temporary: measure which way macOS scrolls a real Chromium page."""
import subprocess, time
import pyautogui, Quartz
from playwright.sync_api import sync_playwright
from operon.executor import desktop

print("natural:", subprocess.run(["defaults","read","-g","com.apple.swipescrolldirection"],capture_output=True,text=True))
print("screen", pyautogui.size(), "corners", pyautogui.FAILSAFE_POINTS, "AX", Quartz.CGPreflightPostEventAccess())
def raw(v, h):
    pyautogui.moveTo(X, Y)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, v, h))
with sync_playwright() as p:
    b = p.chromium.launch(headless=False, args=["--window-position=0,30","--window-size=900,650"])
    pg = b.new_page(no_viewport=True)
    pg.set_content("<body style='margin:0;width:40000px;height:40000px;background:linear-gradient(90deg,red,blue)'><script>window.ev=[];addEventListener('wheel',e=>ev.push([e.deltaX,e.deltaY]),{passive:true})</script>")
    pg.bring_to_front(); time.sleep(3)
    X, Y = 400, 400
    cases = [("raw vertical +3", lambda: raw(3,0)), ("raw vertical -3", lambda: raw(-3,0)),
      ("raw horizontal +3", lambda: raw(0,3)), ("raw horizontal -3", lambda: raw(0,-3))]
    for n in (3,-3,13,-13,-10):
        cases.append((f"pyautogui.hscroll({n})", lambda n=n: pyautogui.hscroll(n, x=X, y=Y)))
    for px in (300,-300,1300,-1300,-1000):
        cases.append((f"FIX _hscroll({px}px)", lambda px=px: desktop._hscroll(px, X, Y)))
    for name, fn in cases:
        pg.evaluate("ev.length=0;scrollTo(20000,20000)"); time.sleep(.6)
        fn(); time.sleep(1.5)
        x,y,ev = pg.evaluate("[scrollX-20000,scrollY-20000,ev]")
        print(f"{name:28} moved x={x} y={y} wheel={ev}", flush=True)
    b.close()
