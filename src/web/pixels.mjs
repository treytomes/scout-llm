import {crop} from './camera.mjs';

// Integer raster only. No canvas, text, observer cursors or wall-clock input.
const colors = {
  fog:'111923', floor:'efe4cb', seam:'d8cbae', wall:'536371', brick:'738595',
  edge:'293542', dark:'394455', light:'fffaf0', steel:'b0c6ce', coral:'fa735c',
  mint:'4fcbad', square:'428bed', disc:'ec5155', wood:'c48048', straw:'f3bc73',
  glaze:'48b1ae', hand:'ffc45c', bead:'a45bce',
};
const palette = Object.fromEntries(Object.entries(colors).map(([k,v]) =>
  [k, v.match(/../g).map(c=>parseInt(c,16))]));

export function tile(kind, carried = null) {
  const pixels = Array(256).fill(kind === 'fog' ? 'fog' : 'floor');
  function rect(x,y,w,h,color) {
    for(let j=y;j<y+h;j++) pixels.fill(color, j*16+x, j*16+x+w);
  }
  function ellipse(cx,cy,rx,ry,color) {
    for(let y=0;y<16;y++) for(let x=0;x<16;x++) {
      if (((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1) pixels[y*16+x]=color;
    }
  }
  if (kind !== 'fog') {
    rect(0,15,16,1,'seam'); rect(15,0,1,16,'seam');
  }
  switch(kind) {
    case 'wall':
      rect(0,0,16,16,'wall'); rect(0,0,15,7,'brick');
      rect(0,8,7,7,'brick');rect(8,8,8,7,'brick');break;
    case 'box':
      rect(1,1,13,13,'edge'); rect(2,2,11,11,'wood');rect(3,3,9,9,'straw');
      for(let n=3;n<=11;n++) {rect(n,n,1,1,'wood');rect(14-n,n,1,1,'wood');} break;
    case 'bowl':
      ellipse(7,9,6,5,'edge');ellipse(7,9,5,4,'glaze');ellipse(7,6,7,4,'edge');
      ellipse(7,6,6,3,'light');ellipse(7,6,5,2,'dark');break;
    case 'square':
      rect(2,2,12,12,'edge');rect(3,3,10,10,'square');rect(4,4,7,1,'light');break;
    case 'disc': case 'bead': {
      const r=kind==='bead'?3:6;
      ellipse(7,7,r,r,'edge');ellipse(7,7,r-1,r-1,kind);rect(6,8-r,2,1,'light');break;
    }
    case 'hand':
      rect(3,7,11,6,'edge');rect(5,13,8,3,'edge');rect(6,12,6,4,'hand');
      for(const [x,y] of [[4,4],[7,2],[10,3]]) {
        rect(x,y,4,8,'edge');rect(x+1,y+1,2,8,'hand');
      }
      rect(1,7,4,4,'edge');rect(2,8,3,2,'hand');rect(4,9,9,3,'hand');break;
  }
  if (kind==='coral' || kind==='mint') {
    rect(6,6,4,9,'edge');rect(7,7,2,7,kind);
    ellipse(7.5,4,4,4,'edge');ellipse(7.5,4,3,3,'steel');rect(6,2,2,2,'light');
  }
  if (carried) {
    const icon=tile(carried);
    // Cut out the object's background so the grasp remains visible.
    for(let n=0;n<256;n++) if(icon[n] !== 'floor' && icon[n] !== 'seam') pixels[n]=icon[n];
  }
  return pixels;
}

export function sensor(state) {
  const view=crop(state.board,...state.pose);
  view[3][1]='hand';
  const rgb=Array(64*64*3);
  view.forEach((row,y)=>row.forEach((kind,x)=>{
    const sprite=tile(kind,kind==='hand'?state.held[0]:null);
    sprite.forEach((color,n)=>{
      const at=((y*16+(n>>4))*64+x*16+(n%16))*3;
      [rgb[at],rgb[at+1],rgb[at+2]]=palette[color];
    });
  }));
  return {rgb,contact:state.contact,holding:state.held[0]!==null};
}

export function paint(canvas,rgb) {
  const ctx=canvas.getContext('2d');
  const image=ctx.createImageData(64,64);
  for(let i=0,j=0;i<rgb.length;i+=3,j+=4) {
    image.data[j]=rgb[i];image.data[j+1]=rgb[i+1];image.data[j+2]=rgb[i+2];image.data[j+3]=255;
  }
  ctx.putImageData(image,0,0);
}

// The observer deliberately has more information than the sensor.
export function paintBoard(canvas,state,targets) {
  const ctx=canvas.getContext('2d');
  const size=canvas.width/8;
  const unit=size/16;
  const [sx,sy,f]=state.pose;
  state.board.forEach((row,y)=>row.forEach((kind,x)=>{
    tile(kind).forEach((color,n)=>{
      ctx.fillStyle='#'+colors[color];
      ctx.fillRect(x*size+n%16*unit,y*size+(n>>4)*unit,unit,unit);
    });
  }));
  ctx.save();
  ctx.translate((sx+.5)*size,(sy+.5)*size);
  ctx.scale(unit,unit);
  ctx.rotate(f*Math.PI/2);
  // Scout: a gold rover with a front arrow and a dark visor.
  for(const [c,x,y,w,h] of [['edge',-6,-4,12,10],['hand',-5,-3,10,8],['edge',-4,-2,8,4],
    ['light',-3,-1,2,2],['light',1,-1,2,2],['edge',-1,-7,2,1],['edge',-2,-6,4,1],['edge',-3,-5,6,1]]) {
    ctx.fillStyle='#'+colors[c];ctx.fillRect(x,y,w,h);
  }
  ctx.restore();
  targets.forEach(([x,y],i)=>{
    const color=i?'mint':'coral';
    ctx.save();ctx.translate(x*size,y*size);ctx.scale(unit,unit);
    ctx.lineWidth=1;ctx.strokeStyle='#'+colors[color];
    const inset=i?2:1;ctx.strokeRect(inset,inset,16-2*inset,16-2*inset);
    ctx.fillStyle='#'+colors.edge;ctx.fillRect(i?10:0,0,6,6);
    ctx.fillStyle='#'+colors[color];ctx.font='bold 5px monospace';ctx.fillText(i?'N':'T',i?11.5:1.5,4.7);ctx.restore();
  });
}
