import {Room, limit} from './room.mjs';

const format='scout-playroom/1';
const episode='capture-1';
const encoder=new TextEncoder();
export const maxBytes=8*1024*1024;
const profile=JSON.stringify({...new Room().header,episode});

function snapshot(room) {
  if (!(room instanceof Room) || JSON.stringify({...room.header,episode})!==profile ||
      room.tick<1 || room.tick>limit) throw Error('Expected a nonempty M1 room');
  return room.history;
}

function bytes(text) {
  if (typeof text!=='string' || text.length>maxBytes) throw Error('Invalid recording size');
  const raw=encoder.encode(text);
  if (raw.length>maxBytes) throw Error('Recording exceeds 8 MiB');
  return raw;
}

export function encode(room) {
  const history=snapshot(room).map((frame,n)=>n===0?frame:{
    ...frame,input:{...frame.input,episode,request:`step-${n}`},
  });
  const text=JSON.stringify({format,partition:'development',header:{...room.header,episode},history});
  bytes(text);
  return text;
}

export function decode(text) {
  bytes(text);
  const archive=JSON.parse(text);
  const frames=archive?.history;
  if (archive?.format!==format || archive.partition!=='development' ||
      !Array.isArray(frames) || frames.length<2 || frames.length>limit+1)
    throw Error('Unsupported recording');
  const room=new Room();
  for(let n=1;n<frames.length;n++) {
    room.submit({...frames[n].input,episode:room.header.episode});
    if(room.tick!==n) throw Error('Recording is out of order');
  }
  // Compare original bytes, not parsed evidence: duplicate keys, whitespace,
  // altered snapshots, transport IDs and even signed zero must not disappear.
  if(encode(room)!==text) throw Error('Recording does not match replay');
  return room;
}

export async function episodeKey(text) {
  const digest=await crypto.subtle.digest('SHA-256',bytes(text));
  return Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
}

function observation({sensor,motion}) {
  return Object.freeze({sensor,motion});
}

function* project(frames,graspsOnly) {
  for(let n=1;n<frames.length;n++) {
    const previous=frames[n-1], current=frames[n];
    const {intents,nudge}=current.input;
    const action=intents[0].verb;
    if(graspsOnly) {
      if(previous.sensor.holding || action!=='grasp' || nudge ||
         intents.slice(1).some(a=>a.verb!=='wait')) continue;
      yield Object.freeze({input:observation(previous),target:current.sensor.holding});
    } else {
      yield Object.freeze({before:observation(previous),action,after:observation(current)});
    }
  }
}

// Snapshot now, not when next() is first called. Only projection is lazy.
export function transitions(room) {return project(snapshot(room),false);}
export function graspExamples(room) {return project(snapshot(room),true);}
