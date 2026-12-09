#!/usr/bin/env python3
"""Deadman-safe web teleop for the LIMO base (#43). http://<robot>:8888

- Publishes geometry_msgs/Twist on /cmd_vel at 20 Hz.
- Commands are hard-clamped: |vx| <= 0.20 m/s, |wz| <= 0.6 rad/s (lab rule <= 0.3 m/s;
  limo_base itself has no speed clamp).
- Deadman: the page re-sends the command every 100 ms while a button/key is held; if
  nothing arrives for 0.3 s the node publishes zero. Releasing, leaving the page, losing
  focus or losing Wi-Fi all stop the robot.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

VX_MAX, WZ_MAX, DEADMAN_S, PORT = 0.20, 0.6, 0.3, 8888
# Speed-up is ramped (stopping is immediate): 0.25 m/s commands reversing direction
# overshot to 0.312 m/s on /odom (2026-12-08), so cap 0.20 m/s + 0.4 m/s^2 ramp.
DV_STEP, DW_STEP = 0.02, 0.06   # per 50 ms tick
lock = threading.Lock()
cmd = {"vx": 0.0, "wz": 0.0, "t": 0.0}
estop = {"on": False}   # latched by STOP; only "Clear stop" releases it
odom = {"vx": 0.0, "wz": 0.0, "max_vx": 0.0, "t": 0.0}


def clamp(v, m):
    return max(-m, min(m, v))


class Teleop(Node):
    def __init__(self):
        super().__init__("web_teleop")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_timer(0.05, self.tick)
        self.last_log = 0.0
        self.out_vx = self.out_wz = 0.0
        self.get_logger().info(
            f"web_teleop on :{PORT} (vx<={VX_MAX} m/s, wz<={WZ_MAX} rad/s, deadman {DEADMAN_S}s)")

    def on_odom(self, m):
        with lock:
            odom["vx"] = m.twist.twist.linear.x
            odom["wz"] = m.twist.twist.angular.z
            odom["max_vx"] = max(odom["max_vx"], abs(odom["vx"]))
            odom["t"] = time.time()

    @staticmethod
    def ramp(cur, target, step):
        """Slowing down / stopping is immediate; speeding up (or reversing) is ramped."""
        if target == 0.0 or (cur * target >= 0 and abs(target) <= abs(cur)):
            return target
        if cur * target < 0:          # reversing: stop first, then ramp up
            cur = 0.0
        return cur + max(-step, min(step, target - cur))

    def tick(self):
        now = time.time()
        with lock:
            live = now - cmd["t"] <= DEADMAN_S and not estop["on"]
            tvx, twz = (cmd["vx"], cmd["wz"]) if live else (0.0, 0.0)
        vx = self.out_vx = self.ramp(self.out_vx, tvx, DV_STEP)
        wz = self.out_wz = self.ramp(self.out_wz, twz, DW_STEP)
        t = Twist()
        t.linear.x, t.angular.z = float(vx), float(wz)
        self.pub.publish(t)
        if (vx or wz) and now - self.last_log > 1.0:
            self.last_log = now
            self.get_logger().info(
                f"cmd vx={vx:+.2f} wz={wz:+.2f} | odom vx={odom['vx']:+.3f} max|vx|={odom['max_vx']:.3f}")


PAGE = r"""<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1,user-scalable=no">
<title>LIMO teleop</title><style>
body{font-family:sans-serif;background:#111;color:#eee;margin:0;padding:12px;user-select:none;-webkit-user-select:none;touch-action:none}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;max-width:420px;margin:auto}
button{font-size:28px;height:90px;border:0;border-radius:12px;background:#2a5;color:#fff}
button.on{background:#7f7}#stop{background:#c22;grid-column:1/4}
#s{text-align:center;font-size:18px;margin:10px}.w{color:#f66}
</style></head><body>
<div id=s>hold a button (or arrow keys) to drive - release = stop</div>
<div style="text-align:center;margin:8px">speed <input id=sp type=range min=0.05 max=0.20 step=0.05 value=0.15> <b id=spv>0.15</b> m/s</div>
<div class=g>
<button data-v="1" data-w="0.6">&#8598;</button><button data-v="1" data-w="0">&#8593;</button><button data-v="1" data-w="-0.6">&#8599;</button>
<button data-v="0" data-w="0.6">&#8634;</button><button data-v="0" data-w="0" style="background:#444">&#9632;</button><button data-v="0" data-w="-0.6">&#8635;</button>
<button data-v="-1" data-w="0.6">&#8601;</button><button data-v="-1" data-w="0">&#8595;</button><button data-v="-1" data-w="-0.6">&#8600;</button>
<button id=stop>STOP (latch)</button><button id=clr style="grid-column:1/4;background:#555;height:50px;font-size:18px">Clear stop</button></div>
<script>
let cur=null,timer=null;const sp=document.getElementById('sp');sp.oninput=()=>spv.textContent=(+sp.value).toFixed(2);
function send(v,w){fetch('/cmd?vx='+v+'&wz='+w,{method:'POST',cache:'no-store'}).catch(()=>{})}
function start(v,w,b){stop();cur=[v,w];if(b)b.classList.add('on');const f=()=>send(cur[0]*sp.value,cur[1]);f();timer=setInterval(f,100)}
function stop(){if(timer)clearInterval(timer);timer=null;cur=null;document.querySelectorAll('button.on').forEach(b=>b.classList.remove('on'));send(0,0)}
document.querySelectorAll('button[data-v]').forEach(b=>{b.addEventListener('pointerdown',e=>{e.preventDefault();b.setPointerCapture(e.pointerId);start(+b.dataset.v,+b.dataset.w,b)});
['pointerup','pointercancel','lostpointercapture'].forEach(ev=>b.addEventListener(ev,stop))});
document.getElementById('stop').onclick=()=>{stop();fetch('/estop',{method:'POST'})};document.getElementById('clr').onclick=()=>fetch('/reset',{method:'POST'});window.addEventListener('blur',stop);document.addEventListener('visibilitychange',stop);
const K={ArrowUp:[1,0],ArrowDown:[-1,0],ArrowLeft:[0,0.6],ArrowRight:[0,-0.6]};let held=null;
addEventListener('keydown',e=>{if(K[e.key]&&held!==e.key){held=e.key;start(...K[e.key])}if(e.key==' '){stop();fetch('/estop',{method:'POST'})}});
addEventListener('keyup',e=>{if(e.key===held){held=null;stop()}});
setInterval(()=>fetch('/status',{cache:'no-store'}).then(r=>r.json()).then(j=>{s.innerHTML='odom vx '+j.vx.toFixed(2)+' m/s &middot; max '+(j.max_vx>0.3?'<span class=w>':'<span>')+j.max_vx.toFixed(2)+'</span> m/s'+(j.odom_age>1?' &middot; <span class=w>NO ODOM</span>':'')+(j.estop?' &middot; <span class=w>E-STOP LATCHED</span>':'')}).catch(()=>{s.innerHTML='<span class=w>robot unreachable - stopped</span>'}),500);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif p == "/status":
            with lock:
                s = dict(vx=odom["vx"], wz=odom["wz"], max_vx=odom["max_vx"],
                         odom_age=time.time() - odom["t"], estop=estop["on"])
            self._send(200, json.dumps(s), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/estop":
            with lock:
                estop["on"] = True
                cmd.update(vx=0.0, wz=0.0, t=0.0)
            return self._send(200, "estop", "text/plain")
        if u.path == "/reset":
            with lock:
                estop["on"] = False
                cmd.update(vx=0.0, wz=0.0, t=0.0)
            return self._send(200, "reset", "text/plain")
        if u.path != "/cmd":
            return self._send(404, "not found", "text/plain")
        q = parse_qs(u.query)
        try:
            vx = clamp(float(q.get("vx", ["0"])[0]), VX_MAX)
            wz = clamp(float(q.get("wz", ["0"])[0]), WZ_MAX)
        except ValueError:
            vx = wz = 0.0
        if vx != vx or wz != wz:  # NaN
            vx = wz = 0.0
        with lock:
            if estop["on"]:
                return self._send(423, "estop", "text/plain")
            cmd.update(vx=vx, wz=wz, t=time.time())
        self._send(200, "ok", "text/plain")


def main():
    rclpy.init()
    node = Teleop()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        try:
            for _ in range(5):
                node.pub.publish(Twist())
                time.sleep(0.02)
        except Exception:
            pass
        srv.shutdown()


if __name__ == "__main__":
    main()
