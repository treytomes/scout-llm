import {decode,encode,episodeKey,maxBytes} from './capture.mjs';
import {insertNav} from './nav.js';
import {Room,Replay,batch,demo,limit} from './room.mjs';
import {paint,paintBoard} from './pixels.mjs';

insertNav();
const el=id=>document.getElementById(id);
const directions=['North','East','South','West'];
const names={coral:'coral spoon',mint:'mint spoon',disc:'red disc',square:'blue square'};
const display=value=>names[value] || value || 'empty';
let room, replay, scripted, imported=null, busy=false;
const actors=new Room().header.roster;
const nudge=el('nudge');
nudge.onchange=render;
function select(label,values) {
  const field=document.createElement('select');
  field.setAttribute('aria-label',label);
  for(const v of values) field.add(new Option(String(v),v));
  return field;
}
const controls=actors.map(({id,verbs,body})=>{
  const line=document.createElement('div');line.className='actor';
  const inventory=document.createElement('span');
  const name=document.createElement('strong');name.textContent=id;
  const choices=document.createElement('div');choices.className='choices';
  const verb=select(id+' action',verbs);choices.append(verb);
  verb.onchange=render;
  const coords=body==='hand'?['X','Y'].map(axis=>{
    const label=document.createElement('label');label.textContent=axis+' ';
    const field=select(id+' '+axis,[0,1,2,3,4,5,6,7]);
    label.append(field);choices.append(label);field.onchange=render;
    return field;
  }):[];
  line.append(inventory,name,choices);el('actors').append(line);
  return {verb,coords,inventory};
});
function stage([scout='wait',trey,naomi]=[]) {
  nudge.value='';
  controls[0].verb.value=scout;
  [trey,naomi].forEach((move,i)=>{
    const c=controls[i+1];c.verb.value=move?.[0]??'wait';
    if(move) c.coords.forEach((field,j)=>field.value=move[j+1]);
  });
}
function reset() {
  room=new Room(); scripted=true; replay=null; imported=null;
  el('file-status').textContent='';
  stage(demo[0]);render();
}
function targetsAt(tick) {
  const targets=[[3,3],[4,3]];
  for(const {input} of (imported??room).history.slice(1,tick+1)) {
    input.intents.slice(1).forEach(({x,y},i)=>{if(x!==undefined) targets[i]=[x,y];});
  }
  return targets;
}
function currentTargets() {
  return controls.slice(1).map(c=>c.coords.map(f=>Number(f.value)));
}
function line(frame) {
  const outcomes=frame.results.map((v,i)=>`${actors[i].id}: ${v.replace(/coral|mint/g,display)}`);
  return `${frame.input.tick} · ${outcomes.join('  /  ')}`;
}
function showMotion(motion) {
  el('motion').hidden=!motion;
  if (!motion) return;
  const {intent,forward,right,turn}=motion;
  el('command').textContent=intent ? `Last: ${intent}` : 'No command yet';
  let description='Stationary';
  if (forward) description=forward>0?'Forward':'Backward';
  if (right) description=right>0?'Right':'Left';
  if (turn) description=turn>0?'Turned right':'Turned left';
  el('movement').textContent=description;
  for (const axis of ['forward','right','turn']) {
    const value=motion[axis];
    el(axis).textContent=value>0?`+${value}`:String(value);
    el(axis).classList.toggle('active',value!==0);
  }
}
function render() {
  const player=replay??room;
  const {tick,frame}=player;
  const full=room.tick===limit;
  const locked=busy||!!replay||scripted||full;
  el('reset').disabled=busy;
  el('download').disabled=busy||!!replay||!room.tick;
  el('open').disabled=busy||!!replay;
  el('file').disabled=busy||!!replay;
  el('mode').textContent=imported?'File replay':replay?'Replay':scripted?'Demo':'Manual';
  el('tick').textContent=`Tick ${Math.max(tick,0)} / ${replay?(imported??room).tick:scripted?demo.length:limit}`;
  el('step').textContent=replay?'Next':'Step';
  el('step').disabled=busy||(replay?replay.done:full);
  el('manual').disabled=busy||!!replay||!scripted;
  el('replay').disabled=busy||(!replay&&!room.tick);
  el('replay').textContent=replay?'Exit replay':'Replay';
  el('error').textContent=replay && replay.error!==null?`Replay stopped: mismatch at tick ${replay.error}.`:'';
  el('heading').textContent=replay?'Recorded actions':'Next actions';
  el('hint').textContent=replay?'Read only. Exit to resume your room.':full?'Tick limit reached. Replay or reset.':scripted?
    'Two spoons · Step through six turns, or switch to Manual to choose actions.':
    'Nudge only when all three wait. Hands reach X 2–4, Y 3–5 from the top left.';
  if (replay) nudge.value=frame?.input?.nudge??'';
  nudge.disabled=locked || controls.some(c=>c.verb.value!=='wait');
  showMotion(frame?.motion);
  const targets=replay?targetsAt(tick):currentTargets();
  controls.forEach(({verb,coords,inventory},i)=>{
    verb.disabled=locked || !!nudge.value;
    inventory.textContent=frame?`Holding: ${display(frame.state.held[i])}`:'—';
    coords.forEach((field,j)=>{field.disabled=locked;if(replay)field.value=targets[i-1][j];});
    if(replay)verb.value=frame?.input?.intents[i].verb??'wait';
  });
  for(const id of ['board','eye']) el(id).hidden=!frame;
  el('past').replaceChildren();
  if(!frame) {
    for(const id of ['position','objects','contact','grip','latest']) el(id).textContent='—';
    return;
  }
  const {state,sensor}=frame;
  paintBoard(el('board'),state,targets);paint(el('eye'),sensor.rgb);
  const [x,y,f]=state.pose;
  el('position').textContent=`Scout (${x},${y}) · ${directions[f]}  /  T (${targets[0]})  N (${targets[1]})`;
  const objects=['Walls around perimeter.'];
  state.board.forEach((row,j)=>row.forEach((kind,i)=>{
    if(!['floor','wall'].includes(kind))objects.push(`${display(kind)} (${i},${j})`);
  }));
  el('objects').textContent=objects.join(' · ');
  for(const [id,label,on] of [['contact','Contact',sensor.contact],['grip','Holding',sensor.holding]]) {
    el(id).textContent=`${label}: ${on?'yes':'no'}`;el(id).classList.toggle('on',on);
  }
  el('latest').textContent=tick?line(frame):'Ready · No actions yet.';
  for (const prev of (imported??room).history.slice(1,tick).reverse()) {
    const li=document.createElement('li');li.textContent=line(prev);el('past').append(li);
  }
}
let saved;
el('reset').onclick=reset;
el('manual').onclick=()=>{scripted=false;stage();render();};
el('step').onclick=()=>{
  if(replay) replay.next();
  else {
    const moves=currentTargets().map((xy,i)=>[controls[i+1].verb.value,...xy]);
    const input=batch(room,controls[0].verb.value,...moves);
    if (nudge.value) input.nudge=nudge.value;
    room.submit(input);
    if(room.tick>=demo.length)scripted=false;
    stage(scripted?demo[room.tick]:[]);
  }
  render();
};
function beginReplay(source) {
  const moves=currentTargets().map((xy,i)=>[controls[i+1].verb.value,...xy]);
  saved={moves:[controls[0].verb.value,...moves],direction:nudge.value};
  replay=new Replay(source.header,source.history);
}

el('replay').onclick=()=>{
  if(replay) {
    if(imported) el('file-status').textContent='';
    imported=null; replay=null; stage(saved.moves); nudge.value=saved.direction;
  } else beginReplay(room);
  render();
};

async function recording(file) {
  if(busy || replay) return;
  busy=true;
  const status=el('file-status');
  status.textContent=file?'Checking recording…':'Preparing recording…';
  render();
  try {
    if(file && file.size>maxBytes) throw Error('Oversize');
    const text=file ? new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(await file.arrayBuffer())
                    : encode(room);
    const source=file?decode(text):room;
    const key=await episodeKey(text);
    if(file) {
      beginReplay(source);
      imported=source;
    } else {
      const a=document.createElement('a');
      a.download=`playroom-${key}.json`;
      a.href=URL.createObjectURL(new Blob([text],{type:'application/json'}));
      try {a.click();} finally {URL.revokeObjectURL(a.href);}
    }
    status.textContent=`${file?'Imported replay':'Download prepared'} · ${source.tick} ticks · ${key}`;
  } catch {
    status.textContent=file?'Cannot open recording. Use an unchanged M2 file up to 8 MiB.':
      'Cannot prepare recording. Use HTTPS or localhost and try again.';
  } finally {
    busy=false;render();
  }
}

el('download').onclick=()=>recording(null);
el('open').onclick=()=>el('file').click();
el('file').onchange=()=>{
  const file=el('file').files[0];
  el('file').value='';
  if(file) recording(file);
};
reset();
