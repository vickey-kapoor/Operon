"""Temporary: one action in its own process, so a crash names itself."""
import sys, faulthandler
faulthandler.enable()
kind, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
X, Y = 400, 400
if kind == "raw":
    import pyautogui, Quartz
    pyautogui.moveTo(X, Y)
    e = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, a, b)
    print("   fields axis1", Quartz.CGEventGetIntegerValueField(e, Quartz.kCGScrollWheelEventDeltaAxis1),
          "axis2", Quartz.CGEventGetIntegerValueField(e, Quartz.kCGScrollWheelEventDeltaAxis2), flush=True)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
elif kind == "lib":
    import pyautogui
    pyautogui.hscroll(a, x=X, y=Y)
elif kind == "fix":
    from operon.executor import desktop
    desktop._hscroll(a, X, Y)
elif kind == "info":
    import pyautogui, Quartz
    print("screen", pyautogui.size(), "pointer", pyautogui.position(), "may post", Quartz.CGPreflightPostEventAccess(), flush=True)
