"use strict";

// Oblique projection in the tag frame. Dimensions are metres.
const handAzimuth = -55 * Math.PI / 180;
const handElevation = 28 * Math.PI / 180;
const measuredColor = "#73d4ff";

function oblique([x, y, z]) {
  const horizontal = -Math.sin(handAzimuth)*x + Math.cos(handAzimuth)*y;
  const depth = Math.cos(handAzimuth)*x + Math.sin(handAzimuth)*y;
  return [horizontal, -Math.sin(handElevation)*depth + Math.cos(handElevation)*z];
}

class HandView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.camera = null;
  }

  fit(points, width, height) {
    const projected = points.map(oblique);
    const us = projected.map(p => p[0]), vs = projected.map(p => p[1]);
    const loU = Math.min(...us), hiU = Math.max(...us);
    const loV = Math.min(...vs), hiV = Math.max(...vs);
    const roomX = Math.max(30, width - 92), roomY = Math.max(30, height - 67);
    const prev = this.camera;
    if (prev && prev.width === width && prev.height === height &&
        Math.max(hiU-prev.u, prev.u-loU)*prev.scale < roomX/2 &&
        Math.max(hiV-prev.v, prev.v-loV)*prev.scale < roomY/2) return;
    const scale = Math.min(roomX/Math.max(.42, hiU-loU+.07), roomY/Math.max(.21, hiV-loV+.06));
    this.camera = {width, height, u:(loU+hiU)/2, v:(loV+hiV)/2, scale};
  }

  pixel(point) {
    const [u,v] = oblique(point);
    const c = this.camera;
    return [c.width/2+(u-c.u)*c.scale, c.height/2-(v-c.v)*c.scale];
  }

  path(points, color, width, fill=false) {
    if (!points.length) return;
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(...this.pixel(points[0]));
    for (const point of points.slice(1)) ctx.lineTo(...this.pixel(point));
    if (fill) {
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
  }

  grid(points) {
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const cx = Math.round((Math.min(...xs)+Math.max(...xs))*5);
    const cy = Math.round((Math.min(...ys)+Math.max(...ys))*5);
    const z = Math.floor((Math.min(...points.map(p => p[2]))-.025)*10)/10;
    const radius = Math.min(40, Math.ceil(Math.max(this.camera.width,this.camera.height)/this.camera.scale*10)+2);
    for (let k=-radius;k<=radius;k++) {
      const x = (cx+k)/10, y = (cy+k)/10;
      this.path([[x,(cy-radius)/10,z],[x,(cy+radius)/10,z]],"#314745",1);
      this.path([[(cx-radius)/10,y,z],[(cx+radius)/10,y,z]],"#314745",1);
    }
  }

  orientationKey(w,h) {
    const ctx = this.ctx;
    ctx.font = "600 11px Arial";
    const x0=30, y0=h-19;
    for (const [name,vec] of [["X",[1,0,0]],["Y",[0,1,0]],["Z",[0,0,1]]]) {
      const [du,dv]=oblique(vec), x=x0+du*19, y=y0-dv*19;
      ctx.beginPath(); ctx.moveTo(x0,y0); ctx.lineTo(x,y);
      ctx.strokeStyle="#9ab1af"; ctx.lineWidth=1.5; ctx.stroke();
      ctx.fillStyle="#d5e3e1"; ctx.fillText(name,x+2,y+(name==="X"?9:-2));
    }
    ctx.textAlign="right";ctx.fillText("10 cm grid",w-10,h-8);ctx.textAlign="left";
  }

  skeleton(joints, topology, color, fillColor) {
    if (!joints || !topology) return;
    const ctx = this.ctx;
    this.path(topology.palm.map(i => joints[i]), fillColor, 0, true);
    for (const chain of topology.fingers) this.path(chain.map(i => joints[i]),color,2.4);
    ctx.fillStyle=color;
    for (const point of joints) {
      ctx.beginPath();ctx.arc(...this.pixel(point),2.5,0,2*Math.PI);ctx.fill();
    }
  }

  draw(state) {
    const rect=this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const w=rect.width, h=rect.height, ratio=window.devicePixelRatio || 1;
    if (this.canvas.width!==Math.round(w*ratio) || this.canvas.height!==Math.round(h*ratio)) {
      this.canvas.width=Math.round(w*ratio);this.canvas.height=Math.round(h*ratio);
    }
    const ctx=this.ctx;
    ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
    ctx.lineCap="round";ctx.lineJoin="round";
    const scene=state?.hand_scene;
    const hands=[];
    for (const [side,wrist] of Object.entries(state?.wrists || {})) {
      const joints=scene?.measured[side]?.joints;
      hands.push({side,wrist,joints,color:measuredColor,fill:"#355f70",label:(side==="left"?"Left":"Right")+(joints?"":" wrist")});
    }
    if (!hands.length) {this.camera=null;return;}
    const trails=Object.values(scene?.trails || {});
    const points=hands.flatMap(hand => [hand.wrist,...(hand.joints || [])]);
    points.push(...trails.flat());
    this.fit(points,w,h);
    this.grid(points);
    this.orientationKey(w,h);
    for (const trail of trails) this.path(trail,"#548496",1.5);
    for (const hand of hands) {
      this.skeleton(hand.joints,scene?.topology,hand.color,hand.fill);
      const [x,y]=this.pixel(hand.wrist);
      ctx.fillStyle=hand.color;
      if (hand.side==="right") {
        ctx.fillRect(x-3.5,y-3.5,7,7);
      } else {
        ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();
      }
    }
    const labels=[];
    ctx.font="600 13px Arial";
    for (const hand of hands) {
      const [x,y]=this.pixel(hand.wrist);
      const width=ctx.measureText(hand.label).width+10;
      const left=Math.max(2,Math.min(x+8,w-width-2));
      let top=Math.max(2,Math.min(y+4,h-21));
      if (labels.some(b => left<b.right && left+width>b.left && Math.abs(top-b.top)<20)) top=Math.max(2,top-23);
      labels.push({left,right:left+width,top});
      ctx.fillStyle="#152523e8";ctx.fillRect(left,top,width,18);
      ctx.fillStyle=hand.color;ctx.fillText(hand.label,left+5,top+13);
    }
  }
}
