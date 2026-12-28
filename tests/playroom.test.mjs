import test from 'node:test';
import assert from 'node:assert/strict';
import {Room, Replay, demo, batch, initial} from '../src/web/room.mjs';
import {sensor, tile} from '../src/web/pixels.mjs';
import {crop} from '../src/web/camera.mjs';

function act(room, ...moves) {
  return room.submit(batch(room, ...moves));
}
function complete() {
  const room = new Room();
  for (const moves of demo) act(room, ...moves);
  return room;
}
function inventory(state) {
  return [...state.board.flat().filter(x => !['floor','wall'].includes(x)),
    ...state.held.filter(Boolean)].sort();
}

test('fixed fixture, complete demo, first grab wins and blocked motion lasts one tick', () => {
  const r = complete();
  const [start, offered, grabbed, moved, blocked, turned, end] = r.history;
  assert.deepEqual(start.state.pose, [3,4,0]);
  assert.deepEqual(offered.state.board[3].slice(3,5), ['coral','mint']);
  assert.deepEqual(grabbed.state.held, ['coral',null,null]);
  assert.match(grabbed.results[2], /empty/i);
  assert.deepEqual(moved.state.pose,[3,3,0]);
  assert.deepEqual(blocked.state.pose,moved.state.pose);
  assert.equal(blocked.sensor.contact,true);
  assert.deepEqual(turned.state.pose,[3,3,1]);
  assert.equal(turned.sensor.contact,false);
  assert.equal(end.sensor.holding,true);
  assert.deepEqual(end.state.held,['coral','mint',null]);
  assert.notDeepEqual(end.sensor.rgb,turned.sensor.rgb);
  for (const frame of r.history) assert.deepEqual(inventory(frame.state),
    ['bead','bowl','box','coral','disc','mint','square']);
});

test('release, occupied target, empty hand, reach and push chains', () => {
  const r = new Room();
  act(r, ...demo[0]); act(r,'grasp');
  assert.equal(act(r,'push').sensor.contact,true);
  assert.equal(act(r,'release').sensor.holding,false);
  assert.equal(act(r,'push').sensor.contact,true);
  assert.match(act(r,'wait',['grasp',1,3]).results[1],/reach/i);
  assert.match(act(r,'wait',['grasp',3,4]).results[1],/occupied|scout/i);
  act(r,'left');
  assert.equal(act(r,'push').state.board[4][1],'bead');
  act(r,'step'); assert.equal(act(r,'push').sensor.contact,true);
  act(r,'grasp');act(r,'step');assert.equal(act(r,'step').sensor.contact,true);
  assert.equal(act(r,'release').sensor.holding,true);
  act(r,'right'); assert.equal(act(r,'release').sensor.holding,false);
});

test('atomic validation and deduplication before stale checks', () => {
  const r=new Room(); const input=batch(r,...demo[0]); const original=structuredClone(input);
  const receipt=r.submit(input); input.intents[1].x=1;act(r,'wait');
  assert.deepEqual(r.submit(original),receipt);
  const before=r.history;
  for(const edit of [q=>q.tick++, q=>q.tick--,q=>q.episode='other',q=>q.intents.pop(),
    q=>q.intents[2].id='Trey',q=>q.intents[2].verb='push',q=>q.intents[1].x=1.2,
    q=>q.intents[2].y=9,q=>q.intents[0].extra=true,q=>q.request='']) {
    const q=batch(r,'grasp',['grasp',2,3],['place',2,5]);edit(q);assert.throws(()=>r.submit(q));
  }
  assert.throws(()=>r.submit(input));assert.deepEqual(r.history,before);
  assert.throws(()=>new Room().submit(original));
});

test('profile, not name, grants actions; snapshots cannot change live state',()=>{
  const r=new Room(['Scout','Rae','Naomi']);
  const first=act(r,...demo[0]);assert.equal(first.state.board[3][3],'coral');
  assert.throws(()=>{r.header.roster[1].reach[0]=0});
  assert.throws(()=>{first.state.board[3][3]='floor'});
  assert.throws(()=>{r.history[0].sensor.rgb[0]=0});
  assert.equal(r.header.roster[1].id,'Rae');
});

test('128 tick bound preserves retry and replay',()=>{
  const r=new Room();const q=batch(r,'wait');const first=r.submit(q);
  for(let i=1;i<128;i++)act(r,'wait');
  assert.throws(()=>act(r,'step'));assert.deepEqual(r.submit(q),first);
  const p=new Replay(r.header,r.history);while(!p.done)p.next();assert.equal(p.tick,128);
});

test('replay recomputes the full demo',()=>{
  const r=complete();const p=new Replay(r.header,r.history);
  for(let i=1;i<=6;i++) {p.next();assert.equal(p.tick,i);assert.deepEqual(p.frame.sensor,r.history[i].sensor);}
  assert.ok(p.done); assert.equal(p.error,null);
});
for(const [key,tick,damage] of [['initial RGB',0,f=>f.sensor.rgb[3]++],['initial state',0,f=>f.state.pose[0]++],
  ['outcome',2,f=>f.results[1]='changed'],['state',3,f=>f.state.pose[0]++],['RGB',4,f=>f.sensor.rgb[7]++],['holding',5,f=>f.sensor.holding=false]]) {
  test('replay halts on '+key,()=>{
    const r=complete(), old=r.history, copy=structuredClone(old);damage(copy[tick]);
    const p=new Replay(r.header,copy);for(let k=0;k<7;k++)p.next();
    assert.equal(p.error,tick);assert.equal(p.tick,tick-1);assert.deepEqual(r.history,old);
  });
}

test('private sensor, blocker, facing and hidden changes',()=>{
  const s=initial();const a=sensor(s);assert.deepEqual(Object.keys(a).sort(),['contact','holding','rgb']);
  assert.equal(a.rgb.length,64*64*3);assert.ok(a.rgb.every(v=>Number.isInteger(v)&&v>=0&&v<256));
  s.board[1][3]='bead';s.held[2]=null;assert.deepEqual(sensor(s),a);
  s.board[2][3]='floor';const b=sensor(s);s.board[1][3]='floor';assert.notDeepEqual(sensor(s),b);
  const grid=Array.from({length:8},(_,y)=>Array.from({length:8},(_,x)=>x+10*y));
  for (const [f,n] of [33,44,53,42].entries())assert.equal(crop(grid,3,4,f)[2][1],n);
  assert.equal(crop(s.board,1,1,0)[0][1],'fog');
  assert.equal(crop(s.board,1,1,0)[2][1],'wall');
});

test('distinct pixel tiles and hand appearance',()=>{
  const kinds=['fog','floor','box','wall','square','disc','bowl','bead','coral','mint','hand'];
  assert.equal(new Set(kinds.map(k=>JSON.stringify(tile(k)))).size,kinds.length);
  const s=initial(),before=sensor(s);s.held[0]='mint';assert.notDeepEqual(before.rgb,sensor(s).rgb);
});
