#!/usr/bin/env python3
"""Deadman-safe web teleop for the LIMO base (#43). http://<robot>:8888

- Publishes geometry_msgs/Twist on /cmd_vel at 20 Hz.
- Commands are hard-clamped: |vx| <= 0.20 m/s, |wz| <= 0.6 rad/s (lab rule <= 0.3 m/s;
  limo_base itself has no speed clamp).
- Deadman: the page re-sends the command every 100 ms while a button/key is held; if
  nothing arrives for 0.3 s the node publishes zero. Releasing, leaving the page, losing
  focus or losing Wi-Fi all stop the robot.

#205 options (defaults keep the #43 behaviour):
  --auto-topic /cmd_vel_auto   also forward an autonomous source (Nav2 with cmd_vel_out:=cmd_vel_auto,
                               capture_yolo --mode auto) under the same caps, ramp and E-STOP; the
                               operator's live command wins; the auto command is dropped after 0.3 s.
  --map                        show /map with the robot pose (TF map -> base_footprint) and its trail,
                               so the operator can cover the whole arena.
  --markers targets/markers    (#208, with --map) also draw a visualization_msgs/MarkerArray on the map:
                               remembered objects (#204 target_markers) and stations, with a list under
                               the map - so the laptop browser shows the objects without RViz.
  With --map and --auto-topic, the page can send a Nav2 goal: tick "click = Nav2 goal", then click the map
  (geometry_msgs/PoseStamped on /goal_pose, facing away from the robot). The robot still only moves through
  the forwarded auto command, under the caps, the deadman and the E-STOP.
The latched E-STOP is also published on /teleop/estop (std_msgs/Bool, transient local).
"""
import argparse
import json
import math
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

VX_MAX, WZ_MAX, DEADMAN_S, PORT = 0.20, 0.6, 0.3, 8888
# Speed-up is ramped (stopping is immediate): 0.25 m/s commands reversing direction
# overshot to 0.312 m/s on /odom (2026-12-08), so cap 0.20 m/s + 0.4 m/s^2 ramp.
DV_STEP, DW_STEP = 0.02, 0.06   # per 50 ms tick
lock = threading.Lock()
cmd = {"vx": 0.0, "wz": 0.0, "t": 0.0}
estop = {"on": False}   # latched by STOP; only "Clear stop" releases it
odom = {"vx": 0.0, "wz": 0.0, "max_vx": 0.0, "t": 0.0}
auto = {"vx": 0.0, "wz": 0.0, "t": 0.0}
src = {"now": "idle"}
mapview = {"png": None, "meta": None, "pose": None, "trail": [], "marks": {}}
goal = {"pending": None, "can": False}
map_reset = {"pending": False}
init_pose = {"pending": None}
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _load_stations():
    try:
        import yaml
        cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "arena.yaml").read_text(encoding="utf-8")) or {}
        out = []
        for s in cfg.get("stations") or []:
            p = s.get("pose") or {}
            x, y, yaw = p.get("x_m"), p.get("y_m"), p.get("yaw_deg")
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and isinstance(yaw, (int, float)):
                out.append(dict(name=str(s["name"]), x=float(x), y=float(y), yaw_deg=float(yaw)))
        return out
    except Exception:
        return []


def clamp(v, m):
    return max(-m, min(m, v))


def png_gray(rows) -> bytes:
    """8-bit greyscale PNG from a list of equal-length bytes rows (top row first), stdlib only."""
    h, w = len(rows), len(rows[0])

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def grid_png(msg) -> bytes:
    """OccupancyGrid -> PNG (free white, occupied black, unknown grey; north up)."""
    w, h = msg.info.width, msg.info.height
    lut = bytes(205 if v < 0 else (254 if v < 25 else (0 if v > 65 else 128)) for v in range(-128, 128))
    data = bytes((v + 128) & 0xFF for v in msg.data)
    rows = [data[r * w:(r + 1) * w].translate(lut) for r in range(h)]
    return png_gray(rows[::-1])


class Teleop(Node):
    def __init__(self, auto_topic="", show_map=False, port=PORT, markers_topic=""):
        super().__init__("web_teleop")
        self.port = port
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.estop_pub = self.create_publisher(Bool, "/teleop/estop", LATCHED)
        self.estop_pub.publish(Bool(data=False))
        self.last_estop = False
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        if auto_topic:
            self.create_subscription(Twist, auto_topic, self.on_auto, 10)
        if show_map:
            from tf2_ros import Buffer, TransformListener
            self.tf = Buffer()
            self.tf_listener = TransformListener(self.tf, self)
            self.create_subscription(OccupancyGrid, "/map", self.on_map, LATCHED)
            self.create_timer(0.2, self.update_pose)
            if auto_topic:
                from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
                self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
                self.initpose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
                goal["can"] = True
            if markers_topic:
                from visualization_msgs.msg import MarkerArray
                self.create_subscription(MarkerArray, markers_topic, self.on_markers, LATCHED)
            try:
                from slam_toolbox.srv import Reset as SlamReset
                self._slam_reset_cls = SlamReset
                self.slam_reset_cli = self.create_client(SlamReset, "/slam_toolbox/reset")
            except ImportError:
                self._slam_reset_cls = None
                self.slam_reset_cli = None
        else:
            self._slam_reset_cls = None
            self.slam_reset_cli = None
        self.create_timer(0.05, self.tick)
        self.last_log = 0.0
        self.out_vx = self.out_wz = 0.0
        self.get_logger().info(
            f"web_teleop on :{self.port} (vx<={VX_MAX} m/s, wz<={WZ_MAX} rad/s, deadman {DEADMAN_S}s)")

    def on_odom(self, m):
        with lock:
            odom["vx"] = m.twist.twist.linear.x
            odom["wz"] = m.twist.twist.angular.z
            odom["max_vx"] = max(odom["max_vx"], abs(odom["vx"]))
            odom["t"] = time.time()

    def on_auto(self, m):
        with lock:
            auto.update(vx=m.linear.x, wz=m.angular.z, t=time.time())

    def on_map(self, m):
        png = grid_png(m)
        o = m.info.origin
        meta = dict(res=m.info.resolution, w=m.info.width, h=m.info.height, x0=o.position.x, y0=o.position.y)
        with lock:
            mapview.update(png=png, meta=meta)

    def send_goal(self, x, y, yaw=None):
        from geometry_msgs.msg import PoseStamped
        with lock:
            pose = mapview["pose"]
        if yaw is None:
            yaw = math.atan2(y - pose[1], x - pose[0]) if pose else 0.0
        g = PoseStamped()
        g.header.frame_id = "map"
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x, g.pose.position.y = float(x), float(y)
        g.pose.orientation.z, g.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.goal_pub.publish(g)
        self.get_logger().info(f"Nav2 goal from the page: x={x:.2f} y={y:.2f} yaw={yaw:.2f}")

    def send_initpose(self, x, y, yaw=0.0):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        p = PoseWithCovarianceStamped()
        p.header.frame_id = "map"
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.pose.position.x, p.pose.pose.position.y = float(x), float(y)
        p.pose.pose.orientation.z, p.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        p.pose.covariance[0] = 0.25
        p.pose.covariance[7] = 0.25
        p.pose.covariance[35] = 3.14
        self.initpose_pub.publish(p)
        with lock:
            mapview["trail"].clear()
        self.get_logger().info(f"AMCL initialpose from the page: x={x:.2f} y={y:.2f} yaw={yaw:.2f}")

    def clear_map(self):
        with lock:
            mapview["png"] = None
            mapview["meta"] = None
            mapview["trail"].clear()
            mapview["marks"].clear()
        if self.slam_reset_cli is not None and self.slam_reset_cli.service_is_ready():
            self.slam_reset_cli.call_async(self._slam_reset_cls.Request())
            self.get_logger().info("SLAM map reset requested")
        else:
            self.get_logger().info("Cleared web map & trail (no /slam_toolbox/reset service)")

    def on_markers(self, m):
        with lock:
            marks = mapview["marks"]
            for k in m.markers:
                key = f"{k.ns}/{k.id}"
                if k.action == 3:                      # DELETEALL
                    marks.clear()
                elif k.action == 2:                    # DELETE
                    marks.pop(key, None)
                elif k.header.frame_id in ("", "map"):  # ADD / MODIFY; only map-frame markers are drawn
                    c = k.color
                    marks[key] = dict(ns=k.ns, x=round(k.pose.position.x, 3), y=round(k.pose.position.y, 3),
                                      r=round(max(k.scale.x, k.scale.y) / 2, 3), text=k.text, kind=int(k.type),
                                      rgba=[int(c.r * 255), int(c.g * 255), int(c.b * 255), round(c.a, 2)])

    def update_pose(self):
        for child in ("base_footprint", "base_link"):
            try:
                t = self.tf.lookup_transform("map", child, rclpy.time.Time())
            except Exception:
                continue
            q = t.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            x, y = t.transform.translation.x, t.transform.translation.y
            with lock:
                mapview["pose"] = (round(x, 3), round(y, 3), round(yaw, 3))
                tr = mapview["trail"]
                if not tr or math.hypot(x - tr[-1][0], y - tr[-1][1]) >= 0.05:
                    tr.append((round(x, 3), round(y, 3)))
                    del tr[:-4000]
            return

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
            auto_live = now - auto["t"] <= DEADMAN_S and not estop["on"]
            if live:
                tvx, twz, src["now"] = cmd["vx"], cmd["wz"], "operator"
            elif auto_live:
                tvx, twz, src["now"] = clamp(auto["vx"], VX_MAX), clamp(auto["wz"], WZ_MAX), "auto"
            else:
                tvx, twz, src["now"] = 0.0, 0.0, "estop" if estop["on"] else "idle"
            stopped = estop["on"]
            g, goal["pending"] = goal["pending"], None
            ip, init_pose["pending"] = init_pose["pending"], None
            do_clear, map_reset["pending"] = map_reset["pending"], False
        if do_clear:
            self.clear_map()
        if ip is not None:
            self.send_initpose(*ip)
        if g is not None and not stopped:
            self.send_goal(*g)
        if stopped != self.last_estop:
            self.last_estop = stopped
            self.estop_pub.publish(Bool(data=stopped))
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
<canvas id=mc style="display:none;margin:6px auto;max-width:100%;background:#333;border-radius:8px"></canvas>
<div id=mb style="display:none;text-align:center;margin:4px 0"><button id=clrmap style="height:40px;font-size:16px;padding:0 16px;background:#642">Clear map</button> <span id=cm></span></div>
<div id=gl style="display:none;text-align:center"><label><input type=checkbox id=gk> click = Nav2 goal</label><label style="margin-left:10px"><input type=checkbox id=pk> click = Set pose</label> <span id=gm></span></div>
<div id=stb style="display:none;text-align:center;margin:6px 0"></div>
<div id=ol style="max-width:600px;margin:0 auto 6px;font-size:14px;line-height:1.5"></div>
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
setInterval(()=>fetch('/status',{cache:'no-store'}).then(r=>r.json()).then(j=>{s.innerHTML='odom vx '+j.vx.toFixed(2)+' m/s &middot; max '+(j.max_vx>0.3?'<span class=w>':'<span>')+j.max_vx.toFixed(2)+'</span> m/s'+(j.odom_age>1?' &middot; <span class=w>NO ODOM</span>':'')+(j.estop?' &middot; <span class=w>E-STOP LATCHED</span>':'')+' &middot; '+j.src}).catch(()=>{s.innerHTML='<span class=w>robot unreachable - stopped</span>'}),500);
let MI=null,MM=null;const mc=document.getElementById('mc');
function drawMap(j){if(!MI||!MM)return;const sc=Math.min(Math.min(600,innerWidth-24)/MM.w,Math.min(600,innerWidth-24)/MM.h);mc.width=MM.w*sc;mc.height=MM.h*sc;mc.style.display='block';
const c=mc.getContext('2d');c.imageSmoothingEnabled=false;c.drawImage(MI,0,0,mc.width,mc.height);
const P=(x,y)=>[(x-MM.x0)/MM.res*sc,mc.height-(y-MM.y0)/MM.res*sc];
if(j.trail&&j.trail.length){c.strokeStyle='#39f';c.lineWidth=2;c.beginPath();j.trail.forEach((p,i)=>{const q=P(p[0],p[1]);i?c.lineTo(q[0],q[1]):c.moveTo(q[0],q[1])});c.stroke()}
const ms=j.marks||[],rg=m=>'rgba('+m.rgba[0]+','+m.rgba[1]+','+m.rgba[2]+','+m.rgba[3]+')';
ms.filter(m=>m.kind!=9).forEach(m=>{const q=P(m.x,m.y),r=Math.max(m.r/MM.res*sc,3);c.fillStyle=rg(m);c.beginPath();
if(m.kind==1)c.rect(q[0]-r,q[1]-r,2*r,2*r);else c.arc(q[0],q[1],r,0,7);c.fill()});
c.font='bold 13px sans-serif';c.lineWidth=3;c.strokeStyle='#000';c.fillStyle='#ff6';ms.filter(m=>m.kind==9).forEach(m=>{const q=P(m.x,m.y),t=m.ns=='target_labels'?m.text.split(' ')[0]:m.text;c.strokeText(t,q[0]+6,q[1]-6);c.fillText(t,q[0]+6,q[1]-6)});
const tl=ms.filter(m=>m.ns=='target_labels').map(m=>m.text).sort((a,b)=>parseInt(a.slice(1))-parseInt(b.slice(1)));
document.getElementById('ol').innerHTML=tl.length?'<b>objects ('+tl.length+')</b><br>'+tl.map(t=>t.replace(/[<&]/g,'')).join('<br>'):'';
(MM.stations||[]).forEach(st=>{const q=P(st.x,st.y);c.fillStyle='#0ef';c.beginPath();c.arc(q[0],q[1],5,0,7);c.fill();c.font='bold 12px sans-serif';c.lineWidth=3;c.strokeStyle='#000';c.strokeText(st.name,q[0]+7,q[1]+4);c.fillText(st.name,q[0]+7,q[1]+4)});
if(j.pose){const [x,y,a]=j.pose,q=P(x,y);c.fillStyle='#f50';c.beginPath();c.arc(q[0],q[1],6,0,7);c.fill();c.strokeStyle='#f50';c.beginPath();c.moveTo(q[0],q[1]);c.lineTo(q[0]+14*Math.cos(a),q[1]-14*Math.sin(a));c.stroke()}}
document.getElementById('gk').onchange=e=>{if(e.target.checked)document.getElementById('pk').checked=false};
document.getElementById('pk').onchange=e=>{if(e.target.checked)document.getElementById('gk').checked=false};
mc.addEventListener('click',e=>{const isP=document.getElementById('pk').checked,isG=document.getElementById('gk').checked;if(!MM||(!isP&&!isG))return;const b=mc.getBoundingClientRect(),sc=mc.width/MM.w/MM.res;
const px=(e.clientX-b.left)*mc.width/b.width,py=(e.clientY-b.top)*mc.height/b.height,x=MM.x0+px/sc,y=MM.y0+(mc.height-py)/sc;
const url=(isP?'/initpose':'/goal')+'?x='+x.toFixed(3)+'&y='+y.toFixed(3);
fetch(url,{method:'POST'}).then(r=>r.text()).then(t=>{gm.textContent=t+' ('+x.toFixed(2)+', '+y.toFixed(2)+')'})});
let ST_DONE=false;
setInterval(()=>fetch('/map.json',{cache:'no-store'}).then(r=>r.ok?r.json():null).then(m=>{if(!m)return;document.getElementById('mb').style.display=m.goal?'none':'block';if(m.goal){gl.style.display='block';if(!ST_DONE&&m.stations&&m.stations.length){ST_DONE=true;const stb=document.getElementById('stb');stb.style.display='block';m.stations.forEach(st=>{const b=document.createElement('button');b.textContent=st.name;b.style.cssText='height:42px;font-size:16px;padding:0 12px;margin:3px;background:#268';b.onclick=()=>fetch('/goal?x='+st.x+'&y='+st.y+'&yaw='+st.yaw_deg,{method:'POST'}).then(r=>r.text()).then(t=>{gm.textContent=st.name+': '+t});stb.appendChild(b)})}}if(!MM||m.stamp!=MM.stamp){const im=new Image();im.onload=()=>{MI=im};im.src='/map.png?'+m.stamp}MM=m}).catch(()=>{}),3000);
document.getElementById('clrmap').onclick=()=>{fetch('/clear_map',{method:'POST'}).then(r=>r.text()).then(t=>{MI=null;MM=null;const c=mc.getContext('2d');c.clearRect(0,0,mc.width,mc.height);document.getElementById('cm').textContent=t;setTimeout(()=>{document.getElementById('cm').textContent=''},3000)}).catch(()=>{})};
setInterval(()=>fetch('/trail',{cache:'no-store'}).then(r=>r.ok?r.json():null).then(j=>{if(j)drawMap(j)}).catch(()=>{}),1000);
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
                         odom_age=time.time() - odom["t"], estop=estop["on"], src=src["now"])
            self._send(200, json.dumps(s), "application/json")
        elif p in ("/map.json", "/map.png", "/trail"):
            with lock:
                png, meta = mapview["png"], mapview["meta"]
                trail = dict(pose=mapview["pose"], trail=list(mapview["trail"]), marks=list(mapview["marks"].values()))
            if p == "/trail":
                return self._send(200, json.dumps(trail), "application/json")
            if png is None:
                return self._send(404, "no map yet", "text/plain")
            if p == "/map.json":
                return self._send(200, json.dumps({**meta, "stamp": zlib.crc32(png), "goal": goal["can"], "stations": _load_stations()}), "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)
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
        if u.path == "/clear_map":
            with lock:
                if goal["can"]:
                    mapview["trail"].clear()
                    return self._send(200, "trail cleared", "text/plain")
                mapview["png"] = None
                mapview["meta"] = None
                mapview["trail"].clear()
                mapview["marks"].clear()
                map_reset["pending"] = True
            return self._send(200, "map cleared", "text/plain")
        if u.path == "/initpose":
            q = parse_qs(u.query)
            try:
                x, y = float(q["x"][0]), float(q["y"][0])
                yaw = math.radians(float(q.get("yaw", ["0"])[0]))
            except (KeyError, ValueError):
                return self._send(400, "bad pose", "text/plain")
            with lock:
                if not goal["can"]:
                    return self._send(404, "no Nav2 (--auto-topic)", "text/plain")
                init_pose["pending"] = (x, y, yaw)
            return self._send(200, "pose set", "text/plain")
        if u.path == "/goal":
            q = parse_qs(u.query)
            try:
                x, y = float(q["x"][0]), float(q["y"][0])
                yaw = math.radians(float(q["yaw"][0])) if "yaw" in q else None
            except (KeyError, ValueError):
                return self._send(400, "bad goal", "text/plain")
            with lock:
                if not goal["can"]:
                    return self._send(404, "no Nav2 forwarding (--auto-topic)", "text/plain")
                if estop["on"] or not (math.isfinite(x) and math.isfinite(y) and (yaw is None or math.isfinite(yaw))):
                    return self._send(423, "E-STOP latched - goal not sent", "text/plain")
                goal["pending"] = (x, y, yaw)
            return self._send(200, "goal sent", "text/plain")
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
    ap = argparse.ArgumentParser(description="Deadman-safe web teleop for the LIMO base")
    ap.add_argument("--auto-topic", default="", help="forward this Twist topic when no operator command is live")
    ap.add_argument("--map", action="store_true", help="show /map with the robot pose and trail")
    ap.add_argument("--markers", default="", help="with --map: also draw this MarkerArray topic (e.g. targets/markers)")
    ap.add_argument("--port", type=int, default=PORT)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Teleop(args.auto_topic, args.map, args.port, args.markers)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), H)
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
