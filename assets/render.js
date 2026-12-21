// Orthographic sphere rasterizer. Each row uses the union of all seven convex hulls.
// Points and precomputed PCA normal directions come from the manuscript evaluation clouds.
const CloudRenderer = (() => {
const radian = Math.PI/180, initial = {yaw:42, pitch:20, zoom:1};
const unit = t => Math.min(1, Math.max(0,t));
const axes = Array.from({length:256}, (_,i)=>{
  const z=(i+0.5)/256, r=Math.sqrt(1-z*z), a=Math.PI*(3-Math.sqrt(5))*i;
  return [r*Math.cos(a),r*Math.sin(a),z];
});

function bytes(text) {
  const data=atob(text), result=new Uint8Array(data.length);
  for(let i=0;i<data.length;i++) result[i]=data.charCodeAt(i);
  return result;
}
function decodePoints(row,data) {
  const packed=new DataView(bytes(data).buffer);
  const xyz=new Float32Array(packed.byteLength/2);
  for(let i=0;i<xyz.length;i++) {
    const k=i%3;
    xyz[i]=row.mins[k]+(row.maxs[k]-row.mins[k])*packed.getUint16(i*2,true)/65535;
  }
  return xyz;
}

// Keep material coordinates in the original 3D frame across all methods.
function pigments(row, xyz) {
  const ca=Math.cos(initial.yaw*radian), sa=Math.sin(initial.yaw*radian);
  const cb=Math.cos(initial.pitch*radian), sb=Math.sin(initial.pitch*radian);
  const [lo,hi]=row.range, u=(a,k)=>unit((a-lo[k])/(hi[k]-lo[k]));
  const rgb = new Uint8ClampedArray(xyz.length);
  for(let j=0;j<xyz.length;j+=3) {
    const x=xyz[j], y=xyz[j+1], z=xyz[j+2], d=sa*x+ca*z;
    const side=u(ca*x-sa*z,0), height=u(cb*y-sb*d,1), near=u(sb*y+cb*d,2);
    const t=2*side-1, v=2*height-1, f=2*near-1;
    const edge=Math.sqrt(t*t+v*v);
    const r=unit(.55-.55*t-.19*v+.10*f);
    const g=unit(.54+.58*t-.26*v+.16*f);
    const b=unit(.60+.09*t+.49*v-.03*f);
    const pearl=.14+.32*(1-unit(edge))+.04*f;
    const tint = value => 255*(pearl+(1-pearl)*Math.pow(value,.82));
    rgb[j]=tint(r);
    rgb[j+1]=tint(g);
    rgb[j+2]=tint(b);
  }
  return rgb;
}

// A diffuse footprint under the cloud. No extra points are added to the geometry.
function contact(pixels,w,h,cx,cy,rx,ry,alpha) {
  const left=Math.max(0,Math.floor(cx-rx)), right=Math.min(w-1,Math.ceil(cx+rx));
  const y0=Math.max(0,Math.floor(cy-ry)), y1=Math.min(h-1,Math.ceil(cy+ry));
  for(let y=y0;y<=y1;y++){
    const yy=(y-cy)/ry;
    for(let x=left,k=y*w+left;x<=right;x++,k++){
      const xx=(x-cx)/rx, d=1-xx*xx-yy*yy;
      if(d<=0) continue;
      const a=d*d*d*alpha;
      pixels[k]=0xff000000|((255-166*a)<<16)|((255-171*a)<<8)|(255-169*a);
    }
  }
}

function render(s,view) {
  if(!s || !s.width || !s.height) return;
  const {canvas,ctx,row,xyz,rgb,normals,shade}=s;
  const w=s.width, h=s.height;
  if(!s.image || canvas.width!==w || canvas.height!==h) {
    canvas.width=w; canvas.height=h;
    s.image=ctx.createImageData(w,h);
    s.pixels=new Uint32Array(s.image.data.buffer);
    s.depth=new Float32Array(w*h);
  }
  const {pixels,depth}=s;
  pixels.fill(0xffffffff); depth.fill(-Infinity);
  const ca=Math.cos(view.yaw*radian),sa=Math.sin(view.yaw*radian);
  const cb=Math.cos(view.pitch*radian),sb=Math.sin(view.pitch*radian);
  // Fit the union of all seven point clouds to keep the scale consistent.
  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity,zmin=Infinity,zmax=-Infinity;
  const p=row.frame;
  for(let j=0;j<p.length;j+=3){
    const x=ca*p[j]-sa*p[j+2], z=sa*p[j]+ca*p[j+2];
    const y=cb*p[j+1]-sb*z, d=sb*p[j+1]+cb*z;
    xmin=Math.min(xmin,x); xmax=Math.max(xmax,x);
    ymin=Math.min(ymin,y); ymax=Math.max(ymax,y);
    zmin=Math.min(zmin,d); zmax=Math.max(zmax,d);
  }
  const fit=Math.min(.94*w/(xmax-xmin),.865*h/(ymax-ymin));
  const scale=view.zoom*fit, tx=.5*w-(xmax+xmin)*scale*.5, ty=.486*h+(ymax+ymin)*scale*.5;
  const radius=Math.max(1.35,.0061*h*view.zoom), r2=radius*radius, inv=1/radius;
  const ground=ty-ymin*scale;
  contact(pixels,w,h,.493*w,ground+.007*h,(xmax-xmin)*scale*.56,.093*h*view.zoom,.245);
  for(let i=0;i<256;i++){
    const n=axes[i], x=ca*n[0]-sa*n[2], z=sa*n[0]+ca*n[2];
    const y=cb*n[1]-sb*z, d=sb*n[1]+cb*z;
    const light=(-.34*x+.55*y+.76*d)*(d<0?-1:1);
    shade[i]=.62+.38*Math.max(0,light)+.085*Math.abs(d);
  }
  const zmid=(zmin+zmax)/2, iz=.14/(zmax-zmin);
  for(let i=0,j=0;j<xyz.length;i++,j+=3) {
    const x=xyz[j],y=xyz[j+1],z=xyz[j+2],d=sa*x+ca*z;
    const cx=tx+scale*(ca*x-sa*z),cy=ty-scale*(cb*y-sb*d);
    if(cx<-radius || cy<-radius || cx>=w+radius || cy>=h+radius) continue;
    const dep=sb*y+cb*d, base=dep*scale;
    const tone=shade[normals[i]]+(dep-zmid)*iz;
    const cr=rgb[j], cg=rgb[j+1], cb0=rgb[j+2];
    const x0=Math.max(0,Math.ceil(cx-radius)),x1=Math.min(w-1,Math.floor(cx+radius));
    const y0=Math.max(0,Math.ceil(cy-radius)),y1=Math.min(h-1,Math.floor(cy+radius));
    for(let py=y0;py<=y1;py++){
      const dy=py-cy, r=r2-dy*dy;
      for(let px=x0,k=py*w+x0;px<=x1;px++,k++){
        const dx=px-cx, q=r-dx*dx;
        if(q<0) continue;
        const dz=Math.sqrt(q), front=base+dz;
        if(front<=depth[k]) continue;
        depth[k]=front;
        const diffuse=(.62+(.47*dz-.075*dx-.09*dy)*inv)*tone;
        const spec=Math.max(0, (.93*dz-.20*dx-.30*dy)*inv-.84)*155;
        const red=Math.min(255,cr*diffuse+spec), green=Math.min(255,cg*diffuse+spec), blue=Math.min(255,cb0*diffuse+spec);
        pixels[k]=0xff000000|(blue<<16)|(green<<8)|red;
      }
    }
  }
  ctx.putImageData(s.image,0,0);
}


const buffers = new WeakMap();
function project(canvas,row,method) {
  const cloud=row.clouds[method];
  if (!row.frame) row.frame=decodePoints(row,row.hull);
  if (!buffers.has(cloud)) {
    const xyz=decodePoints(row,cloud.data);
    buffers.set(cloud,{xyz,rgb:pigments(row,xyz),normals:bytes(cloud.normal)});
  }
  return {canvas,ctx:canvas.getContext('2d',{alpha:true}),row,cloud,
          shade:new Float32Array(256),...buffers.get(cloud)};
}
return {project,render};
})();
