import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Room, Replay, batch, demo, limit} from '../src/web/room.mjs';

// Original six-tick M0 recording, captured at bf57cbd8 before rules 2.
const fixture = JSON.parse(gunzipSync(readFileSync(new URL('./fixtures/playroom-m0.json.gz', import.meta.url))));
const act = (r,...moves) => r.submit(batch(r,...moves));
const nudge = (r,direction) => r.submit({...batch(r),nudge:direction});
function check(frame,intent,forward=0,right=0,turn=0) {
  assert.deepEqual(frame.motion,{intent,forward,right,turn});
  assert.ok(Object.isFrozen(frame.motion));
  assert.deepEqual(Object.keys(frame.sensor).sort(),['contact','holding','rgb']);
  for (const key of ['forward','right','turn']) {
    if (frame.motion[key]===0) assert.ok(Object.is(frame.motion[key],0));
  }
}
function replay(header,frames,err=null) {
  const p=new Replay(header,frames);
  for(let i=0;i<=frames.length;i++) p.next();
  assert.equal(p.error,err);
  assert.equal(p.tick,(err??frames.length)-1);
  assert.equal(p.done,true);
  assert.deepEqual(p.frame?.sensor,frames[p.tick]?.sensor);
}

test('rules 1 preserves the original recording and rejects nudges',()=>{
  replay(fixture.header,fixture.history);
  const r=new Room(undefined,1);
  assert.equal(r.header.rules,1);
  assert.throws(()=>nudge(r,'back'));
  assert.equal(r.tick,0);
  for(const moves of demo) assert.ok(!Object.hasOwn(act(r,...moves),'motion'));
  assert.throws(()=>new Room(undefined,3));
  replay({...fixture.header,rules:3},fixture.history,0);
});

test('new demo: unchanged pixels, separate motion including reset and moving object',()=>{
  const r=new Room();check(r.frame,null);assert.equal(r.header.rules,2);
  for(const moves of demo) act(r,...moves);
  r.history.forEach((frame,i)=>assert.deepEqual(frame.sensor,fixture.history[i].sensor));
  const [,one,two,three,four,five,six]=r.history;
  check(one,'wait');check(two,'grasp');check(three,'step',1);check(four,'step');
  assert.equal(four.sensor.contact,true);check(five,'right',0,0,1);check(six,'wait');
  assert.notDeepEqual(five.sensor.rgb,six.sensor.rgb);
  const staged=batch(r,'step');staged.intents[0].verb='left';check(six,'wait');
  replay(r.header,r.history);
});

test('no movement for successful or failed push, release, grasp',()=>{
  const r=new Room();check(act(r,'left'),'left',0,0,-1);
  check(act(r,'push'),'push');assert.equal(r.frame.sensor.contact,false);
  check(act(r,'push'),'push');assert.equal(r.frame.sensor.contact,true);
  check(act(r,'step'),'step',1);check(act(r,'grasp'),'grasp');check(act(r,'release'),'release');
});

test('active and passive forward share sensors, but not commands',()=>{
  const a=act(new Room(),'step'), b=nudge(new Room(),'forward');
  check(a,'step',1);check(b,'wait',1);assert.deepEqual(a.sensor,b.sensor);
});

const directions=['forward','right','back','left'];
const axes=[[1,0],[0,1],[-1,0],[0,-1]];
const world=[[0,-1],[1,0],[0,1],[-1,0]];
for(let heading=0;heading<4;heading++) {
  test(`all translations and turns at heading ${heading}`,()=>{
    const r=new Room();
    // Clear the starting cell's west neighbor using a hand.
    act(r,...demo[0]);act(r,'wait',['grasp',2,4]);act(r,'wait',null,['grasp',3,3]);
    for(let k=0;k<heading;k++) check(act(r,'right'),'right',0,0,1);
    for(const [i,d] of directions.entries()) {
      const [dx,dy]=world[(i+heading)%4];const f=nudge(r,d);
      assert.deepEqual(f.state.pose,[3+dx,4+dy,heading]);check(f,'wait',...axes[i]);
      assert.equal(f.sensor.contact,false);
      check(nudge(r,directions[(i+2)%4]),'wait',...axes[(i+2)%4]);
    }
    check(act(r,'left'),'left',0,0,-1);check(act(r,'right'),'right',0,0,1);
    check(act(r,'wait'),'wait');replay(r.header,r.history);
  });
}

test('blocked nudges against bead, wall and box clear after wait and preserve held items',()=>{
  const r=new Room();const blocked=d=>{
    const before=r.frame.state;const after=nudge(r,d);
    check(after,'wait');assert.equal(after.sensor.contact,true);
    assert.deepEqual(after.state,{...before,contact:true});
    const idle=act(r,'wait');check(idle,'wait');assert.equal(idle.sensor.contact,false);
  };
  blocked('left');act(r,...demo[0]);act(r,'grasp');nudge(r,'forward');blocked('forward');
  for(let i=0;i<3;i++)nudge(r,'back');blocked('back');
  assert.equal(r.frame.state.held[0],'coral');replay(r.header,r.history);
});

test('atomic nudge admission and retry identity',()=>{
  const r=new Room();const q={...batch(r),nudge:'right'};
  for(const value of [undefined,null,0,'Left','',false,{},['left']])assert.throws(()=>r.submit({...q,nudge:value}));
  for(const moves of [['step'],['wait',['place',3,3]],['wait',null,['place',4,3]]])
    assert.throws(()=>r.submit({...batch(r,...moves),nudge:'right'}));
  assert.throws(()=>r.submit({...q,extra:true}));assert.equal(r.tick,0);
  const first=r.submit(q);const normal=batch(r);r.submit(normal);
  assert.throws(()=>r.submit({...q,nudge:'back'}));assert.throws(()=>r.submit({...q,nudge:undefined}));
  assert.throws(()=>r.submit({...q,request:normal.request,tick:normal.tick}));
  const {nudge:removed,...without}=q;assert.throws(()=>r.submit(without));
  assert.equal(r.submit(q),first);assert.equal(r.tick,2);
  while(r.tick<limit) act(r,'wait');assert.throws(()=>nudge(r,'back'));
  assert.equal(r.submit(q),first);replay(r.header,r.history);
});

for(const rules of [1,2])test(`rules ${rules}: retry is not a replay tick`,()=>{
  const r=new Room(undefined,rules),q=batch(r);r.submit(q);r.submit(q);
  assert.equal(r.tick,1);replay(r.header,[...r.history,r.frame],2);
});
for(const [name,edit] of Object.entries({missing:f=>delete f.motion,extra:f=>f.motion.x=1,
  intent:f=>f.motion.intent='step',turn:f=>f.motion.turn=1,forward:f=>f.motion.forward=0,
  right:f=>f.motion.right=1,signedZero:f=>f.motion.right=-0})) {
  test('detect motion corruption: '+name,()=>{
    const r=new Room();act(r,'wait');nudge(r,'forward');act(r,'wait');
    const log=structuredClone(r.history);edit(log[2]);replay(r.header,log,2);
    check(r.history[2],'wait',1);assert.equal(r.tick,3);
    delete log[0].motion;replay(r.header,log,0);
  });
}

test('translated equivalent views reveal neither coordinates nor passive cause labels',()=>{
  const r=new Room();nudge(r,'back');nudge(r,'back');act(r,'right');act(r,'right');
  const a=act(r,'wait');nudge(r,'left');const b=act(r,'wait');
  assert.notDeepEqual(a.state.pose,b.state.pose);assert.deepEqual(a.sensor,b.sensor);
  check(a,'wait');check(b,'wait');assert.deepEqual(a.motion,b.motion);
});
