# coding: utf-8
RE
from bluesky import RunEngine
RE = RunEngine({})
from bluesky.callbacks.best_effort import BestEffortCallback
bec = BestEffortCallback()
RE.subscribe(bec)
from bluesky.utils import install_kicker
install_kicker()
from databroker import Broker
db = Broker.named('temp')
RE.subscribe(db.insert)
from bluesky.utils import ProgressBarManager
RE.waiting_hook = ProgressBarManager()
from ophyd.sim import det1, det2
from bluesky.plans import count
dets = [det1, det2]
RE(count(dets))
RE(count(dets))
RE(count(dets, num=5))
RE(count(dets, num=5))
RE(count(dets, num=10))
RE(count(dets, num=10, delay=1))
RE(count(dets, num=5, delay=[1, 2, 3, 4]))
from ophyd.sim import det, motor
from bluesky.plans import scan
scan.__doc__
help(scan)
RE(scan(dets, motor, -1, 1, 10))
RE(scan(dets, motor, -1, 1, 10))
dir (motor)
motor.velocity
dir (motor.velocity)
motor.velocity.get()
motor.velocity.read()
motor.velocity.set(0.1)
RE(scan(dets, motor, -1, 1, 10))
RE(scan(det, motor, -1, 1, 10))
motor.velocity.set(1)
motor.velocity.get()
det
det.read()
det.get()
dets=[det]
RE(scan(dets, motor, -1, 1, 10))
from bluesky.plans import rel_scan
RE(rel_scan(dets, motor, -1, 1, 10))
from bluesky.plans import list_scan
points = [1, 1, 2, 3, 5, 8, 13]
RE(list_scan(dets, motor, points))
help(scan)
from ophyd.sim import det4, motor1, motor2
dets = [det4]
RE(scan(dets,
        motor1, -1.5, 1.5,  # scan motor1 from -1.5 to 1.5
        motor2, -0.1, 0.1,  # ...while scanning motor2 from -0.1 to 0.1
        11))  # ...both in 11 steps
help(RE)
RE(list_scan(dets, motor1, [1, 1, 3, 5, 8], motor2, [25, 16, 9, 4, 1]))
from ophyd.sim import det4, motor1, motor2
dets = [det4] 
from bluesky.plans import grid_scan
from ophyd.sim import det4, motor1, motor2
dets = [det4]   # just one in this case, but it could be more than one
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5))  # scan motor3 from 10 to -10 in 5 steps
from ophyd.sim import motor3
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5))  # scan motor3 from 10 to -10 in 5 steps
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5))  # scan motor3 from 10 to -10 in 5 steps
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5))  # scan motor3 from 10 to -10 in 5 steps
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5))  # scan motor2 from -0.1 to 0.1 in 5 steps
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 30, ## scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 15))  # scan motor2 from -0.1 to 0.1 in 5 steps
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5))  # scan motor3 from 10 to -10 in 5 steps
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5, snake_axes=True 
             ))  # scan motor3 from 10 to -10 in 5 steps
from bluesky.plans import list_grid_scan
RE(list_grid_scan(dets,
                  motor1, [1, 1, 2, 3, 5],
                  motor2, [25, 16, 9]))
RE(list_grid_scan(dets,
                  motor1, [1, 1, 2, 3, 5],
                  motor2, [25, 16, 9])
                  )
ret = RE(list_grid_scan(dets,
                  motor1, [1, 1, 2, 3, 5],
                  motor2, [25, 16, 9])
                     )
ret
db
db[uid]
db[ret]
str(db[ret])
db[-1]
db[0]
db[-1]
db[-2]
db.keys()
dir(db)
db[-2]
h=db[-1]
h.start
h.end
h.table()
db[-1]
db[-1].table
db[-1].table()
db[-1][0]
db[-1].table()[0]
db[-1]
from bluesky.plans import scan

def coarse_and_fine(detectors, motor, start, stop):
    "Scan from 'start' to 'stop' in 10 steps and then again in 100 steps."
    yield from scan(detectors, motor, start, stop, 10)
    yield from scan(detectors, motor, start, stop, 100)
    
RE(coarse_and_fine(dets, motor, -1, 1))
db[-1].table()
db[-1]
db["afffed53-48c0-477e-843e-00e968aa7284"]
db["afffed53-48c0-477e-843e-00e968aa7284"].table()
db["afffed53-48c0-477e-843e-00e968aa7284"]
db[-1]
db[-2]
db[-3]
db['17ffc69b-26f9-43b1-a2f5-14935728fa60']
db['17ffc69b-26f9-43b1-a2f5-14935728fa60']
db['17ffc69b-26f9-43b1-a2f5-14935728fa60'].table()
db[-2].table()
from bluesky.plan_stubs import mv
from ophyd.sim import motor1, motor2

# Move motor1 to 1 and motor2 to 10, simultaneously. Wait for both to arrive.
RE(mv(motor1, 1, motor2, 10))
print (motor1.get(), motor2.get()) 
from bluesky.plan_stubs import mv
from ophyd.sim import motor1, motor2

# Move motor1 to 1 and motor2 to 10, simultaneously. Wait for both to arrive.
RE(mv(motor1, 2, motor2, 12))
print (motor1.get(), motor2.get()) 
def move_then_count():
    "Move motor1 and motor2 into position; then count det."
    yield from mv(motor1, 1, motor2, 10)
    yield from count(dets)

RE(move_then_count())
def move_then_count():
    "Move motor1 and motor2 into position; then count det."
    mv(motor1, 1, motor2, 1)
    count(dets)

RE(move_then_count())
sd
from bluesky.preprocessors import SupplementalData

sd = SupplementalData()
RE.preprocessors.append(sd)
sd.baseline
from ophyd.sim import det1, det2, det3, motor1, motor2

sd.baseline = [det1, det2, det3, motor1, motor2]
from ophyd.sim import det, motor

from bluesky.plans import scan

RE(scan([det], motor, -1, 1, 5))
d=db[-1]
d
d.table()
dir(d)
d.start
d.items()
d.keys()
d.values()
d.devices()
d.fields()
d.data()
d.data('det')
d.stop()
d.stop
d.events
d.events()
d.table("baseline")
d.table("primary")
docs = d.documents(fill=True)
suitcase.csv.export(docs, "~/data/bluesky")
import suitcase
suitcase.csv.export(docs, "~/data/bluesky")
import suitcase.csv
suitcase.csv.export(docs, "~/data/bluesky")
docs
sd
sd.monitors
sd.monitors=[motor]
RE(scan([det], motor, -1, 1, 5))
d=db[-1]
d.table("baseline")
d.table("monitor")
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
from bluesky.utils import ProgressBarManager
RE.waiting_hook = ProgressBarManager()
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
RE.resume()
RE.abort()
RE.abort()
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
RE.stop() 
motor.delay = 1  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
motor.delay = 0.11  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
RE.stop() 
motor.delay = 0.11  # simulate slow motor movement
RE(scan([det], motor, 1, 10, 10))
RE(scan([det], motor, 1, 10, 10), user="alex")
RE(scan([det], motor, 1, 10, 10), user="alex")
db(user="alex")
r=db(user="alex")
dir(r)
r[0]
for x in r:
    print (x)
    
len(r)
ret = [x for x in r]
ret
for msg in count([]):
    print(msg)
    
for msg in count([det]):
    print(msg)
    
summarize_plan(count([det], 3))
from bluesky.simulators import summarize_plan

from bluesky.plans import count, rel_scan

from ophyd.sim import det, motor
summarize_plan(count([det], 3))
summarize_plan(count([det]))
summarize_plan(scan(dets, motor, -1, 1, 10))
summarize_plan(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5))
get_ipython().run_line_magic('ls', '')
import bluesky.plan_stubs as bps
from ophyd.sim import motor1, motor2
RE(bps.mvr(motor1, 1, motor2, 10))
def one_run_one_event(detectors):

    md = {
        # Human-friendly names of detector Devices (useful for searching)
        'detectors': [det.name for det in detectors],

        # The Python 'repr's each argument to the plan
        'plan_args': {'detectors': list(map(repr, detectors))},

        # The name of this plan
        'plan_name': 'one_run_one_event',
    }

    @bpp.stage_decorator(detectors)
    @bpp.run_decorator(md)
    def inner():
        yield from bps.trigger_and_read(detectors)

    return (yield from inner())
    
RE(one_run_one_event([dets]))
RE(one_run_one_event([dets]))import bluesky.preprocessors as bpp
import bluesky.preprocessors as bpp
RE(one_run_one_event([dets]))
dets
det1
det2
RE(one_run_one_event(dets))
RE(one_run_one_event([det1,det2]))
RE(one_run_one_event([det1,det2]))
RE(one_run_one_event([det1,det2]))
md
def one_run_one_event(detectors):

    @bpp.stage_decorator(detectors)
    def inner():
        yield from bps.open_run()
        yield from bps.trigger_and_read(detectors)
        yield from bps.close_run()

    return (yield from inner())
    
RE(one_run_one_event([det1,det2]))
import bluesky.preprocessors as bpp

def one_run_one_event(detectors):

    @bpp.stage_decorator(detectors)
    @bpp.run_decorator()
    def inner():
        yield from bps.trigger_and_read(detectors)

    return (yield from inner())
    
RE(one_run_one_event([det1,det2]))
md = {
    # Human-friendly names of detector Devices (useful for searching)
    'detectors': [det.name for det in detectors],

    # The Python 'repr's each argument to the plan
    'plan_args': {'detectors': list(map(repr, detectors))},

    # The name of this plan
    'plan_name': 'one_run_one_event',
}
import bluesky.preprocessors as bpp

def one_run_one_event(detectors):

    md = {
        # Human-friendly names of detector Devices (useful for searching)
        'detectors': [det.name for det in detectors],

        # The Python 'repr's each argument to the plan
        'plan_args': {'detectors': list(map(repr, detectors))},

        # The name of this plan
        'plan_name': 'one_run_one_event',
    }
    @bpp.stage_decorator(detectors)
    @bpp.run_decorator(md)
    def inner():
        yield from bps.trigger_and_read(detectors)

    return (yield from inner())
    
RE(one_run_one_event([det1,det2]))
import bluesky.preprocessors as bpp

def one_run_one_event(detectors):

    md = {
        # Human-friendly names of detector Devices (useful for searching)
        'detectors': [det.name for det in detectors],

        # The Python 'repr's each argument to the plan
        'plan_args': {'detectors': list(map(repr, detectors))},

        # The name of this plan
        'plan_name': 'one_run_one_event',
    }
    @bpp.stage_decorator(detectors)
    @bpp.run_decorator(md=md)
    def inner():
        yield from bps.trigger_and_read(detectors)

    return (yield from inner())
    
RE(one_run_one_event([det1,det2]))
RE(one_run_one_event([det1,det2]))
r=db[-1]
r
r.table()
dir(r)
d.start()
d.start
import bluesky.preprocessors as bpp
import bluesky.plan_stubs as bps
from ophyd.sim import det, motor
def conditional_break(threshold):
    """Set, trigger, read until the detector reads intensity < threshold"""

    @bpp.stage_decorator([det, motor])
    @bpp.run_decorator()
    def inner():
        i = 0
        while True:
            yield from bps.mv(motor, i)
            readings = yield from bps.trigger_and_read([det])
            if readings['det']['value'] < threshold:
                break
            i += 1
    return (yield from inner())
    
RE(conditional_break(0.2))
RE(conditional_break(5.0))
RE(conditional_break(15.0))
RE(conditional_break(0))
RE.stop()
import bluesky.preprocessors as bpp
import bluesky.plan_stubs as bps
from ophyd.sim import det, motor
def conditional_break(threshold):
    """Set, trigger, read until the detector reads intensity < threshold"""

    @bpp.stage_decorator([det, motor])
    @bpp.run_decorator()
    def inner():
        i = 0
        while True:
            yield fom bps.checkpoint()
            yield from bps.mv(motor, i)
            readings = yield from bps.trigger_and_read([det])
            if readings['det']['value'] < threshold:
                break
            i += 1
    return (yield from inner())
    
import bluesky.preprocessors as bpp
import bluesky.plan_stubs as bps
from ophyd.sim import det, motor
def conditional_break(threshold):
    """Set, trigger, read until the detector reads intensity < threshold"""

    @bpp.stage_decorator([det, motor])
    @bpp.run_decorator()
    def inner():
        i = 0
        while True:
            yield from bps.checkpoint()
            yield from bps.mv(motor, i)
            readings = yield from bps.trigger_and_read([det])
            if readings['det']['value'] < threshold:
                break
            i += 1
    return (yield from inner())
    
RE(conditional_break(0))
RE.stop()
pw
get_ipython().run_line_magic('pwd', '')
RE(one_run_one_event([dets]))
RE(grid_scan(dets,
             motor1, -1.5, 1.5, 3,  # scan motor1 from -1.5 to 1.5 in 3 steps
             motor2, -0.1, 0.1, 5,  # scan motor2 from -0.1 to 0.1 in 5 steps
             motor3, 10, -10, 5, snake_axes=True
             ))
get_ipython().run_line_magic('pwd', '')
catalog = Broker.catalog['test']
get_ipython().run_line_magic('run', '')
Broker
catalog = databroker.catalog['test']
import datbroker
import databroker
catalog = databroker.catalog['test']
catalog = databroker.catalog
catalog
dir (catalog)
catalog = databroker.catalog('test')
catalog = databroker.catalog()
catalog.name
db
db.name
dir(databroker)
databroker.temp
databroker.temp()
databroker.catalog_search_path
databroker.catalog_search_path()
db
dir(db)
db.fs
RE(one_run_one_event([dets]))
RE(scan(dets, motor, -1, 1, 10))
RE.STOP()
RE.stio()
RE.stop()
def doit():
        RE(scan(dets, motor, -1, 1, 10))
        
doit()
RE(scan(dets, motor, -1, 1, 10))
RE(scan(dets, motor, -1, 1, 10))
RE(scan(dets, motor, -1, 1, 10))
RE(scan(dets, motor, -1, 1, 10))
RE(scan(dets, motor, -1, 1, 10))
RE(scan(dets, motor, -1, 1, 10))
dets
from ophyd.sim import img
dets=[img]
RE(scan(dets, motor, -1, 1, 10))
from ophyd.sim import direct_img
dets=[direct_img]
RE(scan(dets, motor, -1, 1, 10))
from ophyd.sim import det1,det2,det3,det4,det5
det1.read()
det1.get()
det2.read()
det3.read()
det4.read()
det5.read()
from ophyd.sim import sig
sig.read()
from ophyd.sim import ad_det
from ophyd.sim import ab_det
ad_det.read()
ab_det.read()
dets=[ad_det]
dets=[ab_det]
RE(scan(dets, motor, -1, 1, 10))
from ophyd.sim import pseudo1x3
pseudo1x3.read()
pseudo1x3.read()
pseudo1x3.read()
dets=[pseudo1x3]
RE(scan(dets, motor, -1, 1, 10))
direct_img
direct_img.read()
direct_img.read()['value'].shape()
direct_img.read()['value'].shape
direct_img.read()['ímg']['value'].shape
direct_img.read()['img']['value'].shape
dir(direct_img)
direct_img.read()
dets=[direct_img.read()]
RE(scan(dets, motor, -1, 1, 10))
dets=[direct_img]
RE(scan(dets, motor, -1, 1, 10))
sm
db
get_ipython().run_line_magic('hist', '-g db')
t=db["7d4a43ca-410f-4caa-b332-b91c87b2188d"].table()
t
dir(t)
get_ipython().run_line_magic('hist', '-g ophyd')
from ophyd import SIgnal
from ophyd import Signal
from ophyd.signal import EpicsSignal
cn="TESTIOC:TESTSINUS:SinCalc"
es = EpicsSignal(cn)
es.read()
es.read()
dir(es)
cn="TESTIOC:TESTSINUS:SinCalc"
es.read()
from ophyd.signal import EpicsSignal
reload(EpicsSignal)
cn="TESTIOC:TESTSINUS:SinCalc"
es = EpicsSignal(cn)
es.read()
dir(es)
es.connected
es.connect
from ophyd.signal import EpicsSigna
es = EpicsSignal(cn)
es.get()
es.get()
get_ipython().run_line_magic('env', 'EPICS_CA_ADDR_LIST=192.168.0.70:54321')
es = EpicsSignal(cn)
es.get()
import importlib
importlib.reload(EpicsSignal)
import ophyd.signal 
import ophyd
importlib.reload(ophyd)
importlib.reload(ophyd.signal)
es = EpicsSignal(cn)
es.get()
es.get()
from ophyd.signal import EpicsSigna
from ophyd.signal import EpicsSignal
es = EpicsSignal(cn)
es.get()
es.get()
es
es = EpicsSignal(cn)
es
es.value
get_ipython().run_line_magic('save', 'test')
get_ipython().run_line_magic('save', 'current_session ~0/')
