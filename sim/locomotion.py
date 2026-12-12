"""Shared 18-DOF CAD kinematics, contact physics and a rate-limited crawl controller.
All coordinates are CAD X-right/Y-rear/Z-up, SI. No chassis pose writes after reset.
"""
from __future__ import annotations
import argparse
from collections import deque
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
CONTROLLER_REVISION = 'contact-crawl-v1.1'

def load_robot():
    return json.loads((ROOT / 'robot.json').read_text(encoding='utf-8'))

def model_hash(robot):
    return hashlib.sha256(json.dumps({'robot':robot,'controllerRevision':CONTROLLER_REVISION}, sort_keys=True).encode()).hexdigest()[:16]

def vectors(robot):
    l = robot['links']
    return (np.array([l['coxaM'], 0, l['hipZ']]),
            np.array([l['upperM']*math.cos(l['upperPitchRad']), 0, l['upperM']*math.sin(l['upperPitchRad'])]),
            np.array([l['lowerM']*math.cos(l['lowerPitchRad']), 0, l['lowerM']*math.sin(l['lowerPitchRad'])]))

def rz(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def ry(pitch):
    c,s=math.cos(pitch),math.sin(pitch)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def fk(robot, i, q):
    leg=robot['legs'][i]; c,u,l=vectors(robot)
    return np.array(leg['anchorM']) + rz(leg['yawRad']+q[0]) @ (c + ry(q[1]) @ (u + ry(q[2]) @ l))

def ik(robot, i, point):
    leg=robot['legs'][i]; links=robot['links']
    p=np.asarray(point)-leg['anchorM']
    yaw=(math.atan2(p[1],p[0])-leg['yawRad']+math.pi)%(2*math.pi)-math.pi
    r,z=math.hypot(p[0],p[1])-links['coxaM'],p[2]-links['hipZ']
    a,b=links['upperM'],links['lowerM']
    cosine=(r*r+z*z-a*a-b*b)/(2*a*b)
    elbow=-math.acos(float(np.clip(cosine,-1,1)))
    alpha=math.atan2(z,r)-math.atan2(b*math.sin(elbow),a+b*math.cos(elbow))
    q=np.array([yaw,links['upperPitchRad']-alpha,links['lowerPitchRad']-links['upperPitchRad']-elbow])
    limits=np.array(robot['actuators']['limitsRad'])
    limited=np.clip(q,limits[:,0],limits[:,1])
    return limited,float(np.linalg.norm(fk(robot,i,limited)-point))

def xml_model(robot, terrain=(), friction=.9, mass_scale=1., effort_scale=1., ground=None):
    links=robot['links']; actuator=robot['actuators']; c,u,l=vectors(robot)
    vec=lambda p:' '.join(f'{float(x):.9g}' for x in p)
    if ground is None:
        geoms=['<geom name="ground" type="plane" size="100 100 .1" friction="%s .02 .002" rgba=".42 .45 .43 1"/>'%friction]
    else:
        # Box ground (e.g. a narrow beam): anything off it is void — there is
        # no infinite plane to catch stray feet.
        glo=np.array(ground['min'],dtype=float);ghi=np.array(ground['max'],dtype=float)
        geoms=[f'<geom name="ground" type="box" pos="{vec((glo+ghi)/2)}" size="{vec((ghi-glo)/2)}" friction="{friction} .02 .002" rgba=".42 .45 .43 1"/>']
    for i,box in enumerate(terrain):
        lo=np.array(box['min'],dtype=float);hi=np.array(box['max'],dtype=float)
        if not np.isfinite([lo,hi]).all() or np.any(hi<=lo): raise ValueError('invalid terrain box')
        geoms.append(f'<geom name="terrain{i}" type="box" pos="{vec((lo+hi)/2)}" size="{vec((hi-lo)/2)}"/>')
    parts=[];act=[]
    for i,leg in enumerate(robot['legs']):
        joints=[]
        for j,name in enumerate(actuator['jointOrder']):
            limit=actuator['limitsRad'][j];axis='0 0 1' if j==0 else '0 1 0'
            joints.append(f'<joint name="{leg["id"]}_{name}" axis="{axis}" range="{vec(limit)}" damping=".15" armature=".003"/>')
            effort=actuator['effortNm'][j]*effort_scale
            # Torque motors: controller applies PD and a torque-speed envelope explicitly.
            act.append(f'<motor joint="{leg["id"]}_{name}" ctrlrange="{-effort} {effort}" gear="1"/>')
        parts.append(f'''<body name="{leg['id']}_yaw" pos="{vec(leg['anchorM'])}" euler="0 0 {leg['yawRad']}">
        {joints[0]}<geom type="capsule" fromto="0 0 0 {vec(c)}" size=".023" mass="{links['yawMassKg']*mass_scale}" rgba=".82 .36 .13 1"/>
        <body name="{leg['id']}_upper" pos="{vec(c)}">{joints[1]}
        <geom type="capsule" fromto="0 0 0 {vec(u)}" size=".023" mass="{links['upperMassKg']*mass_scale}" rgba=".25 .31 .36 1"/>
        <body name="{leg['id']}_lower" pos="{vec(u)}">{joints[2]}
        <geom type="capsule" fromto="0 0 0 {vec(l)}" size=".018" mass="{links['lowerMassKg']*mass_scale}" rgba=".32 .38 .42 1"/>
        <geom name="foot{i}" type="sphere" pos="{vec(l)}" size="{links['footRadiusM']}" mass="{links['footMassKg']*mass_scale}" rgba=".18 .22 .21 1"/>
        </body></body></body>''')
    size=np.array(robot['body']['sizeM'])/2
    return f'''<mujoco model="cad_hexapod_v1"><compiler angle="radian" autolimits="true"/>
    <option timestep=".002" integrator="implicitfast" gravity="0 0 -9.81"/>
    <default><geom friction="{friction} .02 .002" condim="3" solref=".008 1"/></default>
    <worldbody><light pos="0 -1.5 3" dir="0 .35 -1" diffuse=".9 .9 .9"/>{''.join(geoms)}<body name="torso" pos="0 0 {robot['body']['heightM']}"><freejoint/>
    <geom name="chassis" type="box" pos="0 0 .04" size="{vec(size)}" mass="{robot['body']['massKg']*mass_scale}" rgba=".52 .62 .68 1"/>
    {''.join(parts)}</body></worldbody><actuator>{''.join(act)}</actuator></mujoco>'''

class Simulation:
    def __init__(self, robot=None, terrain=(), start=(0,0,0), seed=0, randomize=False, gait=None):
        self.robot=copy.deepcopy(robot or load_robot()); self.rng=np.random.default_rng(seed)
        self.gait={**self.robot['gait'],**(gait or {})}
        self.mass_scale=float(self.rng.uniform(.85,1.15)) if randomize else 1.
        self.friction=float(self.rng.uniform(.55,1.1)) if randomize else .9
        self.effort_scale=float(self.rng.uniform(.75,1.)) if randomize else 1.
        self.delay=float(self.rng.uniform(.01,.06)) if randomize else self.robot['actuators']['delayS']
        self.model=mj.MjModel.from_xml_string(xml_model(self.robot,terrain,self.friction,self.mass_scale,self.effort_scale))
        self.data=mj.MjData(self.model);self.dt=self.model.opt.timestep
        self.joints=[self.model.joint(f'{leg["id"]}_{name}').id for leg in self.robot['legs'] for name in self.robot['actuators']['jointOrder']]
        self.qidx=self.model.jnt_qposadr[self.joints];self.vidx=self.model.jnt_dofadr[self.joints]
        self.foot_ids=np.array([self.model.geom(f'foot{i}').id for i in range(6)])
        self.torso=self.model.body('torso').id
        self.data.qpos[:3]=[start[0],start[1],start[2]+self.gait['heightM']]
        self.data.qpos[3:7]=[1,0,0,0]
        # Feet stay in world coordinates during stance. Swing uses a C2 endpoint profile.
        self.home=np.array([fk(self.robot,i,[0,0,0]) for i in range(6)])
        self.home[:,:2]*=self.gait['spread']
        self.home[:,2]=-self.gait['heightM']+self.robot['links']['footRadiusM']
        for i in range(6): self.data.qpos[self.qidx[3*i:3*i+3]]=ik(self.robot,i,self.home[i])[0]
        mj.mj_forward(self.model,self.data)
        self.feet=self.data.geom_xpos[self.foot_ids].copy();self.swing=np.zeros(6,dtype=bool)
        self.starts=self.feet.copy();self.targets=self.feet.copy()
        self.command=np.zeros(3);self.velocity=np.zeros(3);self.reference=self.data.qpos[:3].copy()
        self.reference_yaw=0.;self.time=0.;self.control_time=0.;self.walk_time=0.
        self.desired=self.data.qpos[self.qidx].copy();self.queue=deque();self.filtered=self.desired.copy()
        self.max_error=0.;self.peak=np.zeros(18);self.saturated=np.zeros(18);self.samples=0
        self.jac=np.zeros((3,self.model.nv));self.fallen=False;self.slip_sum=0.;self.slip_n=0
        self.contact_forces=np.zeros(6);self.saturation_fraction=0.;self.last_command=self.time
        self.forward_command=np.array([0.,-1.])
        self.randomization={'seed':seed,'friction':self.friction,'massScale':self.mass_scale,'effortScale':self.effort_scale,'delayS':self.delay}
    def contacts(self):
        forces=np.zeros(6)
        for k in range(self.data.ncon):
            contact=self.data.contact[k]
            # Adjacent/self contacts cannot count as supporting terrain.
            pair=(int(contact.geom1),int(contact.geom2))
            for i,foot in enumerate(self.foot_ids):
                if foot in pair:
                    other=pair[1] if pair[0]==foot else pair[0]
                    if self.model.geom_bodyid[other]!=0: continue
                    f=np.zeros(6);mj.mj_contactForce(self.model,self.data,k,f)
                    if abs(contact.frame[2])>.7: forces[i]+=max(0.,f[0])
        return forces
    def control(self):
        a=self.robot['actuators'];period=1/a['controlHz']
        # Acceleration limits apply to both translation and yaw commands.
        self.velocity+=np.clip(self.command-self.velocity,[-.08*period,-.08*period,-.5*period],[.08*period,.08*period,.5*period])
        if self.fallen: self.velocity[:]=0
        moving=np.linalg.norm(self.velocity)>1e-4
        if moving or self.swing.any(): self.walk_time+=period
        self.reference[:2]+=self.velocity[:2]*period
        error=self.reference[:2]-self.data.qpos[:2];norm=np.linalg.norm(error)
        if norm>.025: self.reference[:2]=self.data.qpos[:2]+error*.025/norm
        self.reference_yaw+=self.velocity[2]*period
        # Keep body-height reference relative to the current stance terrain, not a teleport.
        stance=[i for i in range(6) if not self.swing[i]]
        self.reference[2]=float(np.median(self.feet[stance,2]))-self.robot['links']['footRadiusM']+self.gait['heightM'] if stance else self.reference[2]
        rotation=rz(self.reference_yaw)
        for i in range(6):
            slot=self.gait['order'].index(i)
            phase=(self.walk_time/self.gait['periodS']-slot/6)%1
            swing_now=phase>=self.gait['duty'] and (moving or self.swing[i])
            if swing_now and not self.swing[i]:
                self.starts[i]=self.feet[i]
                lead=self.velocity[:2]*(self.gait['periodS']*self.gait['duty']*.5)
                self.targets[i]=self.reference+rotation@self.home[i]
                self.targets[i,:2]+=lead
                # Flat-ground baseline: no oracle terrain look-ahead or fictitious foot contact.
                self.targets[i,2]=self.starts[i,2]
            if swing_now:
                u=(phase-self.gait['duty'])/(1-self.gait['duty']);u=float(np.clip(u,0,1))
                blend=u**3*(10+u*(-15+6*u))
                self.feet[i]=self.starts[i]+blend*(self.targets[i]-self.starts[i])
                self.feet[i,2]+=self.gait['liftM']*64*u**3*(1-u)**3
            elif self.swing[i]: self.feet[i]=self.targets[i].copy()
            self.swing[i]=swing_now
        desired=[];self.max_error=0.
        for i in range(6):
            q,error=ik(self.robot,i,rotation.T@(self.feet[i]-self.reference));desired.extend(q);self.max_error=max(self.max_error,error)
        desired=np.array(desired)
        # Static load feedforward. Only torque actuators change the free body's state.
        support=[i for i in range(6) if not self.swing[i]]
        force=np.array([0,0,float(self.model.body_mass.sum())*9.81/max(1,len(support))])
        for i in support:
            mj.mj_jac(self.model,self.data,self.jac,None,self.data.geom_xpos[self.foot_ids[i]],int(self.model.geom_bodyid[self.foot_ids[i]]))
            torque=-self.jac[:,self.vidx[3*i:3*i+3]].T@force
            desired[3*i:3*i+3]+=torque/np.array(a['kp'])
        limits=np.tile(np.array(a['limitsRad']),(6,1));desired=np.clip(desired,limits[:,0],limits[:,1])
        rate=np.tile(a['maxSpeedRadS'],6)*period
        self.filtered+=np.clip(desired-self.filtered,-rate,rate)
        self.queue.append((self.time+self.delay,self.filtered.copy()))
        while self.queue and self.queue[0][0]<=self.time+1e-9: _,self.desired=self.queue.popleft()
    def step(self, seconds, command=(0,0,0)):
        cmd=np.asarray(command,dtype=float)
        if cmd.shape!=(3,) or not np.isfinite(cmd).all(): raise ValueError('finite velocity[3] required')
        speed=np.linalg.norm(cmd[:2]);cmd=cmd.copy()
        if speed>self.gait['speedMps']: cmd[:2]*=self.gait['speedMps']/speed
        cmd[2]=float(np.clip(cmd[2],-.35,.35));self.command=cmd
        steps=max(1,round(min(.25,max(.002,float(seconds)))/self.dt))
        a=self.robot['actuators'];kp=np.tile(a['kp'],6);kd=np.tile(a['kd'],6)
        effort=np.tile(a['effortNm'],6)*self.effort_scale;speed_limit=np.tile(a['maxSpeedRadS'],6)
        for _ in range(steps):
            if self.time>=self.control_time-1e-8:
                self.control();self.control_time+=1/a['controlHz']
            velocity=self.data.qvel[self.vidx]
            torque=kp*(self.desired-self.data.qpos[self.qidx])-kd*velocity
            # Linear torque-speed envelope for driving torque; retain bounded braking.
            driving=torque*velocity>0
            limits=effort*np.where(driving,np.maximum(0.,1-np.abs(velocity)/speed_limit),1.)
            self.data.ctrl[:]=np.clip(torque,-limits,limits)
            if self.fallen: self.data.ctrl[:]=np.clip(-kd*velocity,-effort*.3,effort*.3)
            mj.mj_step(self.model,self.data);self.time+=self.dt
            self.peak=np.maximum(self.peak,np.abs(self.data.actuator_force))
            self.saturated+=np.abs(torque)>=effort*.98;self.samples+=1
            matrix=self.data.xmat[self.torso].reshape(3,3)
            if not np.isfinite(self.data.qpos).all() or matrix[2,2]<math.cos(.7) or self.data.qpos[2]<.11: self.fallen=True
        self.contact_forces=self.contacts()
        for i in range(6):
            if self.contact_forces[i]>1.:
                self.jac[:]=0;mj.mj_jac(self.model,self.data,self.jac,None,self.data.geom_xpos[self.foot_ids[i]],int(self.model.geom_bodyid[self.foot_ids[i]]))
                self.slip_sum+=float(np.linalg.norm((self.jac@self.data.qvel)[:2]));self.slip_n+=1
        return self.state()
    def state(self):
        return {'time':self.time,'position':self.data.qpos[:3].tolist(),'quaternion':self.data.qpos[3:7].tolist(),
                'joints':self.data.qpos[self.qidx].tolist(),'targets':self.desired.tolist(),
                'feet':self.data.geom_xpos[self.foot_ids].tolist(),'contactForces':self.contact_forces.tolist(),
                'fallen':self.fallen,'ikErrorM':self.max_error,'peakTorqueNm':self.peak.tolist(),
                'saturation':float(np.mean(self.saturated/max(1,self.samples))),
                'slipMps':self.slip_sum/max(1,self.slip_n),'modelHash':model_hash(self.robot),'calibrated':False,'controllerRevision':CONTROLLER_REVISION,'policy':'trained-flat' if self.gait!=self.robot['gait'] else 'baseline-crawl'}

def rollout(gait, seconds, seed=0, randomize=False):
    sim=Simulation(seed=seed,randomize=randomize,gait=gait)
    for _ in range(10): sim.step(.1)
    start=sim.data.qpos[:3].copy();start_time=sim.time
    while sim.time-start_time<seconds-1e-6 and not sim.fallen: sim.step(.1,(0,-sim.gait['speedMps'],0))
    state=sim.state();displacement=sim.data.qpos[:3]-start
    progress=-float(displacement[1]);lateral=abs(float(displacement[0]))
    duration=sim.time-start_time;actual_speed=progress/max(.01,duration)
    success=not sim.fallen and progress>sim.gait['speedMps']*seconds*.4 and lateral<.1
    score=progress-2*lateral-1.5*state['slipMps']-.2*state['saturation']-(2 if sim.fallen else 0)
    return score,{'seed':seed,'progressM':progress,'lateralM':lateral,'actualSpeedMps':actual_speed,'durationS':duration,'success':success,
                  'fallen':sim.fallen,'slipMps':state['slipMps'],'saturation':state['saturation'],'peakTorqueNm':state['peakTorqueNm'],
                  'randomization':sim.randomization}

def game_policy():
    policy_path=ROOT/'results'/'flat-locomotion-2026-11-03.json'
    if policy_path.exists():
        policy=json.loads(policy_path.read_text(encoding='utf-8'))
        if policy.get('modelHash')==model_hash(load_robot()) and policy.get('evaluation',{}).get('successRate',0)>=.8:
            return policy['gait']
    return None

def serve():
    sessions={}
    for line in sys.stdin:
        try:
            request=json.loads(line);sid=str(request.get('session','default'))[:80]
            sessions={key:value for key,value in sessions.items() if time.monotonic()-value[1]<60}
            if request.get('op')=='close': sessions.pop(sid,None);result={'closed':True}
            elif request.get('op')=='reset':
                if len(sessions)>=8 and sid not in sessions: raise ValueError('too many simulation sessions')
                sessions[sid]=(Simulation(terrain=request.get('terrain',[]),start=request.get('start',[0,0,0]),gait=game_policy()),time.monotonic())
                result=sessions[sid][0].state()
            else:
                if sid not in sessions: raise ValueError('simulation session missing; reset required')
                sim,_=sessions[sid];result=sim.step(request.get('seconds',.1),request.get('velocity',[0,0,0]));sessions[sid]=(sim,time.monotonic())
            sessions={key:value for key,value in sessions.items() if time.monotonic()-value[1]<60}
            print(json.dumps({'id':request.get('id'),'state':result}),flush=True)
        except Exception as exc: print(json.dumps({'id':locals().get('request',{}).get('id'),'error':str(exc)}),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['serve','train','evaluate','export-trajectory'])
    parser.add_argument('--output');parser.add_argument('--policy');parser.add_argument('--seconds',type=float,default=8)
    parser.add_argument('--generations',type=int,default=4);parser.add_argument('--population',type=int,default=10)
    parser.add_argument('--seed',type=int,default=17);parser.add_argument('--trials',type=int,default=5)
    args=parser.parse_args()
    if args.command=='serve': serve();return
    if not math.isfinite(args.seconds) or not .1<=args.seconds<=3600: parser.error('seconds must be between .1 and 3600')
    if args.trials<1 or args.population<2 or args.generations<1: parser.error('positive trials/generations and population>=2 required')
    robot=load_robot();gait=robot['gait'];search=None
    if args.policy:
        policy=json.loads(Path(args.policy).read_text(encoding='utf-8'))
        if policy['modelHash']!=model_hash(robot): raise ValueError('policy model hash mismatch; reevaluation required')
        gait=policy['gait']
    if args.command=='export-trajectory':
        if not args.output: parser.error('export-trajectory requires --output')
        sim=Simulation(gait=gait)
        for _ in range(10): sim.step(.1)
        frames=[]
        for _ in range(round(args.seconds*50)):
            state=sim.step(.02,(0,-sim.gait['speedMps'],0))
            frames.append(json.dumps(state))
            if sim.fallen: break
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text('\n'.join(frames)+'\n',encoding='utf-8')
        print(json.dumps({'frames':len(frames),'fallen':sim.fallen,'hardwareReady':False}))
        return
    if args.command=='train':
        if not args.output: parser.error('train requires --output; historical policies are never overwritten implicitly')
        rng=np.random.default_rng(args.seed)
        names=['periodS','liftM','spread','heightM'];low=np.array([1.6,.02,.74,.21]);high=np.array([4.,.065,.98,.28])
        mean=np.array([gait[n] for n in names]);std=(high-low)*.18;best=-math.inf;logs=[]
        for generation in range(args.generations):
            candidates=np.clip(rng.normal(mean,std,(args.population,4)),low,high);candidates[0]=mean
            rows=[]
            for candidate in candidates:
                g={**gait,**dict(zip(names,map(float,candidate)))}
                # Common seeds within a generation reduce noise; each rollout changes the physical model.
                scores=[rollout(g,args.seconds,args.seed+generation*10+j,True)[0] for j in range(2)]
                score=float(np.mean(scores));rows.append((score,candidate,g))
                if score>best: best=score;best_gait=g
            rows.sort(key=lambda row:row[0],reverse=True);elite=np.array([row[1] for row in rows[:max(2,args.population//4)]])
            mean=elite.mean(axis=0);std=np.maximum(elite.std(axis=0),(high-low)*.025)
            log={'generation':generation,'score':rows[0][0]};logs.append(log);print(json.dumps(log),flush=True)
        gait=best_gait;search={'algorithm':'CEM parameter search (not PPO)','seed':args.seed,'generations':args.generations,'population':args.population,'log':logs}
    trials=[rollout(gait,args.seconds,args.seed+10000+j,True)[1] for j in range(args.trials)]
    result={'format':'hexapod-gait-v1','modelHash':model_hash(robot),'physics':'MuJoCo '+mj.__version__,'calibrated':False,
            'gait':gait,'search':search,'evaluation':{'terrain':'flat','seconds':args.seconds,'trials':trials,
            'successRate':sum(t['success'] for t in trials)/max(1,len(trials))},'hardwareReady':False,
            'limitations':robot['assumptions']}
    if args.output: Path(args.output).parent.mkdir(parents=True,exist_ok=True);Path(args.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
