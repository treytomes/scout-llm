import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {Room,batch,demo} from '../src/web/room.mjs';
import {encode,decode,episodeKey,transitions,graspExamples} from '../src/web/capture.mjs';

function run(moves=demo) {
  const r=new Room();
  for(const m of moves) r.submit(batch(r,...m));
  return r;
}
const place=x=>run([['wait',['place',x,3]]]);
const trial=x=>{const r=place(x);r.submit(batch(r,'grasp'));return r;};

test('same inputs, fresh IDs, same archive and key; altered choice changes identity',async()=>{
  const r=run();const before=r.history;
  const text=encode(r), a=JSON.parse(text);
  assert.equal(text,encode(run()));assert.equal(text,encode(decode(text)));
  assert.equal(a.format,'scout-playroom/1');assert.equal(a.partition,'development');
  assert.equal(a.header.episode,'capture-1');assert.equal(a.history[6].input.request,'step-6');
  assert.equal(await episodeKey(text),createHash('sha256').update(text).digest('hex'));
  assert.notEqual(await episodeKey(text),await episodeKey(encode(trial(3))));
  assert.deepEqual(r.history,before);assert.notEqual(r.header.episode,a.header.episode);
});

test('one and maximum length, normalized transport, blocked and successful nudges',()=>{
  const r=new Room();
  for(let i=1;i<=128;i++) {
    const q={...batch(r),request:'custom'+i,nudge:i===1?'left':'forward'};
    r.submit(q);r.submit(q);
    if(i===1||i===128)assert.equal(decode(encode(r)).tick,i);
  }
  const rows=[...transitions(decode(encode(r)))];assert.equal(rows.length,128);
  assert.equal(rows[0].action,'wait');assert.equal(rows[0].after.sensor.contact,true);
  assert.equal(rows[0].after.motion.forward,0);assert.equal(rows[1].after.motion.forward,1);
  assert.deepEqual([...graspExamples(r)],[]);
});

for(const [name,change] of Object.entries({
  header:a=>a.header.rules=1,renderer:a=>a.header.renderer=2,initial:a=>a.history[0].sensor.rgb[0]++,
  state:a=>a.history[3].state.pose[0]++,motion:a=>a.history[3].motion.forward=0,
  extra:a=>a.private=true,action:a=>a.history[2].input.intents[0].verb='wait',
  duplicate:a=>a.history.push(a.history.at(-1)),skip:a=>a.history.splice(2,1),
  empty:a=>a.history.length=1,oversize:a=>a.history.length=130,
  partition:a=>a.partition='train',identity:a=>a.history[1].input.request='other',
  attempt:a=>a.history[1].input.intents[1].x=-1,
}))test(`refuse altered ${name}`,()=>{
  const a=JSON.parse(encode(run()));change(a);assert.throws(()=>decode(JSON.stringify(a)));
});

test('reject malformed or noncanonical files',()=>{
  const text=encode(run());
  for(const bad of [null,'{','null','\ufeff'+text,text+'\n',' '.repeat(8388609),
    text.replace('{','{"partition":"development",'),text.replace('"turn":0','"turn":-0')])
    assert.throws(()=>decode(bad));
});

test('synchronous validation and snapshot before first next',()=>{
  const old=new Room(undefined,1);old.submit(batch(old));
  for(const api of [encode,transitions,graspExamples])for(const r of [old,new Room(),{},null])assert.throws(()=>api(r));
  const r=place(3);const t=transitions(r),g=graspExamples(r);r.submit(batch(r,'grasp'));
  assert.equal([...t].length,1);assert.equal([...g].length,0);assert.equal([...graspExamples(r)].length,1);
});

test('allowlisted causal observations, frozen data and no teacher interference',()=>{
  const r=run();assert.deepEqual([...graspExamples(r)],[]);
  const rows=[...transitions(r)];assert.equal(rows.length,6);
  rows.forEach((row,i)=>{
    assert.deepEqual(Object.keys(row).sort(),['action','after','before']);assert.ok(Object.isFrozen(row));
    assert.equal(row.action,demo[i][0]);
    for(const [obs,n] of [[row.before,i],[row.after,i+1]]) {
      assert.ok(Object.isFrozen(obs));assert.deepEqual(Object.keys(obs).sort(),['motion','sensor']);
      assert.deepEqual(Object.keys(obs.sensor).sort(),['contact','holding','rgb']);
      assert.deepEqual(Object.keys(obs.motion).sort(),['forward','intent','right','turn']);
      assert.equal(obs.sensor.rgb.length,12288);assert.equal(obs.sensor,r.history[n].sensor);
      assert.equal(obs.motion,r.history[n].motion);assert.ok(Object.isFrozen(obs.sensor.rgb));
    }
  });
  assert.equal(rows[2].after.motion.forward,1);assert.equal(rows[4].after.motion.turn,1);
  const joint=place(3);joint.submit(batch(joint,'grasp',['grasp',2,3]));assert.deepEqual([...graspExamples(joint)],[]);
});

test('paired outcomes, retry, held-hand exclusion and later choices',()=>{
  for(const x of [3,4]) {
    const r=trial(x);const [sample]=graspExamples(r);
    assert.deepEqual(Object.keys(sample).sort(),['input','target']);assert.ok(Object.isFrozen(sample));
    assert.equal(sample.input.sensor.holding,false);assert.equal(sample.input.motion.intent,'wait');
    assert.equal(sample.target,x===3);assert.deepEqual(sample.input,[...transitions(r)][1].before);
    assert.throws(()=>r.submit({...batch(r),nudge:null}));r.submit(r.frame.input);
    if(x===3)r.submit(batch(r,'grasp'));
    r.submit(batch(r,'right'));assert.deepEqual([...graspExamples(r)],[sample]);
  }
});
