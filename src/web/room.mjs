import {motion} from './motion.mjs';
import {sensor} from './pixels.mjs';

function freeze(value) {
  if (value && typeof value==='object' && !Object.isFrozen(value)) {
    if (Array.isArray(value) && typeof value[0]==='number') return Object.freeze(value);
    Object.values(value).forEach(freeze);
    Object.freeze(value);
  }
  return value;
}

export const demo=freeze([
  ['wait',['place',3,3],['place',4,3]],
  ['grasp',null,['grasp',3,3]], ['step'], ['step'], ['right'], ['wait',['grasp',4,3]],
]);
export const limit=128;
const mobile=['wait','left','right','step','grasp','release','push'];
const hand=['wait','grasp','place'];
let sequence=0;
function header(ids,rules) {
  if (rules !== 1 && rules !== 2) throw Error('Unsupported room rules');
  if(ids.length!==3 || new Set(ids).size!==3 || ids.some(id=>typeof id!=='string'||!id))
    throw Error('Expected three distinct participants');
  const roster=ids.map((id,i)=>i===0 ?
    {id,body:'mobile',verbs:mobile,reach:1,view:'local'} :
    {id,body:'hand',verbs:hand,reach:[2,4,3,5],view:'facilitator'});
  return freeze({episode:`room-${++sequence}`,fixture:'room-v1:0',rules,renderer:1,roster});
}

export function initial() {
  const board=Array.from({length:8},(_,y)=>Array.from({length:8},(_,x)=>
    x===0 || x===7 || y===0 || y===7 ? 'wall' : 'floor'));
  board[2][3]='box'; board[4][5]='bowl'; board[4][2]='bead';
  board[3][2]='square'; board[3][5]='disc';
  // The pose belongs to the mobile profile in roster slot 0 in fixture v1.
  const pose=[3,4,0];
  return {board,pose,bodies:[{pose},{},{}],held:[null,'coral','mint'],contact:false};
}

export function batch(room, scout='wait', trey=null, naomi=null) {
  const tick=room.tick+1;
  const intents=room.header.roster.map(({id},i)=>{
    if(i===0) return {id,verb:scout};
    const [verb,x,y]=(i===1?trey:naomi) || ['wait'];
    return verb==='wait'?{id,verb}:{id,verb,x,y};
  });
  return {episode:room.header.episode,tick,request:`step-${tick}`,intents};
}

function fields(obj,keys) {
  if(!obj || typeof obj!=='object' || Array.isArray(obj) || Object.keys(obj).length!==keys.length ||
      keys.some(k=>!Object.hasOwn(obj,k))) throw Error('Invalid command shape');
}

function validate(q,h) {
  const keys=['episode','tick','request','intents'];
  const passive=h.rules===2 && q != null && Object.hasOwn(q,'nudge');
  if (passive) keys.push('nudge');
  fields(q,keys);
  if(q.episode!==h.episode || !Number.isSafeInteger(q.tick) || typeof q.request!=='string' ||
      !q.request.trim() || !Array.isArray(q.intents) || q.intents.length!==h.roster.length)
    throw Error('Invalid episode, request or batch');
  const intents=h.roster.map((actor,i)=>{
    const a=q.intents[i];
    if(a?.id!==actor.id || !actor.verbs.includes(a.verb)) throw Error('Invalid actor or action');
    if(actor.body==='hand' && a.verb!=='wait') {
      fields(a,['id','verb','x','y']);
      if(![a.x,a.y].every(v=>Number.isInteger(v)&&v>=0&&v<8)) throw Error('Invalid target');
      return {id:a.id,verb:a.verb,x:a.x,y:a.y};
    }
    fields(a,['id','verb']);
    return {id:a.id,verb:a.verb};
  });
  const input={episode:q.episode,request:q.request,tick:q.tick,intents};
  if (passive) {
    if (!nudges.includes(q.nudge) || intents.some(a=>a.verb!=='wait'))
      throw Error('A nudge requires a direction and three waits');
    input.nudge=q.nudge;
  }
  return input;
}

const vectors=[[0,-1],[1,0],[0,1],[-1,0]];
const nudges=['forward','right','back','left'];

// A lab intervention acts on the body, not the hand or its motor command.
function translate(state,direction) {
  const [x,y,facing]=state.pose;
  const [dx,dy]=vectors[(facing+nudges.indexOf(direction))%4];
  if (state.board[y+dy][x+dx]!=='floor') {
    state.contact=true;
    return `Nudge ${direction} blocked`;
  }
  state.pose[0]+=dx;
  state.pose[1]+=dy;
  return `Nudge ${direction} succeeded`;
}

const fixed=new Set(['wall','box','bowl']);
function apply(s,actor,index,intent) {
  const {verb}=intent;
  if(verb==='wait') return 'Wait';
  const {board,held}=s;
  let {x,y}=intent;
  if(actor.body==='mobile') {
    const pose=s.bodies[index].pose;
    const [px,py,f]=pose;
    if(verb==='left'||verb==='right') {
      pose[2]=(f+(verb==='left'?3:1))%4;
      return `Turn ${verb}`;
    }
    const [dx,dy]=vectors[f];
    x=px+dx; y=py+dy;
    const item=board[y][x];
    if(verb==='step') {
      if(item!=='floor') {s.contact=true;return `Blocked by ${item}`;}
      pose[0]=x;pose[1]=y;return 'Step forward';
    }
    if(verb==='push') {
      if(held[index] || item==='floor' || fixed.has(item) || board[y+dy]?.[x+dx]!=='floor') {
        s.contact=true;
        return held[index]?'Push refused: hand full':item==='floor'?'Push missed: empty':'Push blocked';
      }
      board[y+dy][x+dx]=item;board[y][x]='floor';return `Push ${item}`;
    }
  } else {
    const [left,right,top,bottom]=actor.reach;
    if(x<left||x>right||y<top||y>bottom) return 'Out of reach';
    if(s.bodies.some(b=>b.pose?.[0]===x && b.pose[1]===y)) return 'Occupied by Scout';
  }
  const item=board[y][x];
  if(verb==='grasp') {
    if(held[index]) return 'Hand full';
    if(item==='floor') return 'Miss: empty cell';
    if(fixed.has(item)) return `Fixed: ${item}`;
    board[y][x]='floor';held[index]=item;return `Grasp ${item}`;
  }
  if(!held[index]) return 'Empty hand';
  if(item!=='floor') return `Occupied: ${item}`;
  board[y][x]=held[index];held[index]=null;
  return `${verb==='place'?'Place':'Release'} ${board[y][x]}`;
}

function snapshot(rules,state,previous=state.pose,input=null,results=[]) {
  const frame={state,input,results,sensor:sensor(state)};
  if (rules===2) frame.motion=motion(previous,state.pose,input?.intents[0].verb ?? null);
  return freeze(frame);
}

function sameMotion(actual,recorded) {
  // JSON conflates -0 and +0. Do not silently accept corrupted motion evidence.
  return recorded != null && Object.keys(recorded).length===4 &&
    Object.keys(actual).every(k=>Object.hasOwn(recorded,k) && Object.is(actual[k],recorded[k]));
}

export class Room {
  #header;
  #frames;
  #requests=new Map();
  constructor(ids=['Scout','Trey','Naomi'],rules=2) {
    this.#header=header(ids,rules);
    this.#frames=[snapshot(rules,initial())];
  }
  get header(){return this.#header;}
  get history(){return this.#frames.slice();}
  get tick(){return this.#frames.length-1;}
  get frame(){return this.#frames.at(-1);}
  submit(raw) {
    const q=validate(raw,this.header);
    const previous=this.#requests.get(q.request);
    if(previous) {
      if(JSON.stringify(q)!==JSON.stringify(previous.input)) throw Error('Conflicting retry');
      return previous;
    }
    if(q.tick!==this.tick+1 || q.tick>limit) throw Error('Tick out of sequence or beyond limit');
    const state=structuredClone(this.frame.state);
    state.contact=false;
    const results=this.header.roster.map((actor,i)=>apply(state,actor,i,q.intents[i]));
    if (q.nudge) results[0]=`Wait · ${translate(state,q.nudge)}`;
    const frame=snapshot(this.header.rules,state,this.frame.state.pose,q,results);
    this.#requests.set(q.request,frame);
    this.#frames.push(frame);
    return frame;
  }
}

export class Replay {
  #room;
  #log;
  tick=-1;
  error=null;
  constructor(saved,log) {
    this.#log=log.slice();
    if (![1,2].includes(saved.rules)) {this.error=0;return;}
    this.#room=new Room(saved.roster.map(a=>a.id),saved.rules);
    const expected={...saved,episode:this.#room.header.episode};
    if(JSON.stringify(expected)!==JSON.stringify(this.#room.header)) this.error=0;
    else this.next();
  }
  get frame(){return this.#room?.history[this.tick];}
  get done(){return this.error!==null || this.tick===this.#log.length-1;}
  next() {
    if(this.done) return;
    const n=this.tick+1, recorded=this.#log[n];
    try {
      if(n) {
        this.#room.submit({...recorded.input,episode:this.#room.header.episode});
        // A live retry returns a cached receipt; a recorded tick must be new.
        if (this.#room.tick!==n) {this.error=n;return;}
      }
      if (this.#room.header.rules===2 && !sameMotion(this.#room.frame.motion,recorded.motion)) {
        this.error=n;return;
      }
      for(const field of ['state','results','sensor']) {
        if(JSON.stringify(recorded[field])!==JSON.stringify(this.#room.frame[field])) {
          this.error=n;return;
        }
      }
      this.tick=n;
    } catch {this.error=n;}
  }
}
