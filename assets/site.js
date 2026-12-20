'use strict';
(() => {
const byId = id => document.getElementById(id);
const make = (tag,cls,text) => {
  const node=document.createElement(tag);
  if(cls) node.className=cls;
  if(text!==undefined) node.textContent=text;
  return node;
};
const icon = name => '<svg class="icon" aria-hidden="true"><use href="#'+name+'"/></svg>';
const clamp=(value,a,b)=>Math.max(a,Math.min(b,value));
const methodNames=CLOUDS[0].clouds.map(cloud=>cloud.name);
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const detail=byId('detail');
const drawings=new Map();
const controllers=[];
let frame=0;
const schedule=()=>{if (!frame && !document.hidden) frame=requestAnimationFrame(tick);};

function mark(group){
  group.dirty=true;
  schedule();
}
function measure(item){
  const box=item.canvas.getBoundingClientRect();
  if(!box.width || !box.height) return;
  const factor=item.kind==='cell'?2.6:2.15;
  const limit=item.kind==='cell'?450:1080;
  const w=Math.min(limit,Math.round(box.width*factor));
  const h=Math.round(w*box.height/box.width);
  if(w!==item.s.width || h!==item.s.height){
    item.s.width=w;item.s.height=h;
    mark(item.group);
  }
}
const sizeWatch=new ResizeObserver(entries=>{
  for(const e of entries){
    const item=drawings.get(e.target);
    if(item)measure(item);
  }
});
const sightWatch=new IntersectionObserver(entries=>{
  for(const entry of entries){
    const item=drawings.get(entry.target);
    if(!item) continue;
    item.visible=entry.isIntersecting;
    if(item.visible){ measure(item);mark(item.group); }
  }
},{rootMargin:'120px'});
function tick(t){
  frame=0;
  let running=false;
  for(const control of controllers){
    const active=control.dialog ? detail.open : !detail.open;
    if(!active) {control.last=0;continue;}
    const onScreen=control.groups.filter(g=>g.items.some(item=>item.visible));
    const play=control.play && onScreen.length;
    const dt=control.last?Math.min(t-control.last,120):0;
    const advance=play && (!control.last || dt>=control.interval);
    if(advance) control.last=t;
    if(!play)control.last=0;
    for(const group of onScreen){
      if(advance){
        group.view.yaw=(group.view.yaw+dt*control.speed)%360;
        group.dirty=true;
      }
      if(!group.dirty)continue;
      for(const item of group.items) {
        if(item.visible) CloudRenderer.render(item.s,group.view);
      }
      group.dirty=false;
    }
    if(play)running=true;
  }
  if(running)schedule();
}
document.addEventListener('visibilitychange',schedule);
const button=(name,tip,action,cls='control')=>{
  const b=make('button',cls);
  b.type='button';
  b.title=tip;b.setAttribute('aria-label',tip);
  b.innerHTML=icon(name);
  b.addEventListener('click',action);
  return b;
};
function setPlayback(control,play){
  control.play=play;
  control.last=0;
  const action=play?'Pause':'Rotate';
  const toggle=control.toggle;
  toggle.innerHTML=icon(play?'pause':'play')+'<span>'+action+'</span>';
  toggle.title=action+' '+control.name;
  toggle.setAttribute('aria-label',toggle.title);
  toggle.setAttribute('aria-pressed',String(play));
  schedule();
}
function restore(group) {
  Object.assign(group.view,group.home);
  mark(group);
}
function controller(id,name,autoplay=false,dialog=false){
  const holder=byId(id);
  const control={name,groups:[],dialog,last:0,speed:autoplay ? .012 : .017,interval:autoplay?32:48};
  control.toggle=button('play','Rotate '+name,()=>setPlayback(control,!control.play));
  const reset=button('reset','Reset '+name,()=>{
    setPlayback(control,false);
    control.groups.forEach(restore);
  });
  reset.insertAdjacentHTML('beforeend','<span>Reset</span>');
  holder.append(control.toggle,reset);
  if(dialog){
    for(const [i,k,l] of [['minus',1/1.18,'Zoom out'],['plus',1.18,'Zoom in']]){
      holder.append(button(i,l,()=>zoom(control.groups[0],k)));
    }
  }
  setPlayback(control,autoplay && !reduced.matches);
  controllers.push(control);
  return control;
}
function groupFor(control,row,pose={}){
  const home={yaw:row.yaw,pitch:row.pitch,zoom:1,...pose};
  const group={row,home,control,view:{...home},dirty:true,items:[]};
  control.groups.push(group);
  return group;
}
function zoom(group,amount){
  if(!group)return;
  group.view.zoom=clamp(group.view.zoom*amount,.6,3.5);
  mark(group);
}
function mount(group,index,holder,kind){
  const {row,view,control}=group;
  const canvas=make('canvas');
  const item={kind,canvas,group,visible:false,index,s:CloudRenderer.project(canvas,row,index)};
  const label=()=>canvas.setAttribute('aria-label',row.label+', '+methodNames[item.index]+'. Use arrow keys to rotate, + or − to zoom, and 0 to reset.');
  label();
  canvas.tabIndex=kind==='cell' && index!==0?-1:0;
  const events=new AbortController();
  const listen=(event,fn,opts={})=>canvas.addEventListener(event,fn,{signal:events.signal,...opts});
  let drag=null;
  listen('pointerdown',e=>{
    if(!e.isPrimary || e.button!==0)return;
    if(control.play)setPlayback(control,false);
    canvas.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw:view.yaw,pitch:view.pitch};
  });
  listen('pointermove',e=>{
    if(!drag || drag.id!==e.pointerId)return;
    const speed=clamp(165/canvas.clientWidth,.34,1.26);
    view.yaw=drag.yaw+(e.clientX-drag.x)*speed;
    view.pitch=clamp(drag.pitch+(e.clientY-drag.y)*speed*.74,-87,87);
    mark(group);
  });
  for(const type of ['pointerup','lostpointercapture','pointercancel']){
    listen(type,e=>{if(drag && drag.id===e.pointerId) drag=null;});
  }
  listen('wheel',e=>{
    if(kind!=='detail' && !e.shiftKey && !e.ctrlKey && !e.metaKey)return;
    e.preventDefault();
    const d=e.deltaY||e.deltaX;
    zoom(group,Math.exp(-d*(e.deltaMode===1 ? .03 : .002)));
  },{passive:false});
  listen('dblclick',()=>{setPlayback(control,false);restore(group);});
  listen('keydown',e=>{
    if(!['ArrowDown','ArrowUp','ArrowRight','ArrowLeft','+','=','-','0',' '].includes(e.key))return;
    e.preventDefault();
    if(e.key===' '){setPlayback(control,!control.play);return;}
    setPlayback(control,false);
    if(e.key==='0')restore(group);
    if(e.key==='ArrowLeft')view.yaw-=7;
    if(e.key==='ArrowRight')view.yaw+=7;
    if(e.key==='ArrowUp')view.pitch=Math.max(-87,view.pitch-5);
    if(e.key==='ArrowDown')view.pitch=Math.min(87,view.pitch+5);
    if(e.key==='+'||e.key==='=')zoom(group,1.16);
    if(e.key==='-')zoom(group,1/1.16);
    mark(group);
  });
  item.switchTo=next=>{
    item.index=next;item.s=CloudRenderer.project(canvas,row,next);label();measure(item);mark(group);
  };
  item.remove=()=>{
    sizeWatch.unobserve(canvas);sightWatch.unobserve(canvas);
    drawings.delete(canvas);events.abort();canvas.remove();
  };
  group.items.push(item);
  holder.append(canvas);
  drawings.set(canvas,item);
  sizeWatch.observe(canvas);
  sightWatch.observe(canvas);
  return item;
}

const compareControl=controller('detail-controls','both views',false,true);
function showDetail(source){
  const row=source.row;
  setPlayback(source.control,false);
  byId('detail-title').textContent=row.dataset+' · '+row.label;
  const box=byId('detail-pair');
  const group=groupFor(compareControl,row);
  Object.assign(group.view,source.view);
  for(const index of [0,5]){
    const side=make('div','side');
    const choice=make('select');
    choice.setAttribute('aria-label',index===0?'Left method':'Right method');
    for(const [i,name] of methodNames.entries())choice.add(new Option(name,i,false,i===index));
    side.append(choice);box.append(side);
    const item=mount(group,index,side,'detail');
    choice.addEventListener('change',()=>item.switchTo(Number(choice.value)));
  }
  detail.showModal();
  schedule();
}
detail.addEventListener('close',()=>{
  setPlayback(compareControl,false);
  for(const group of compareControl.groups)for(const item of group.items)item.remove();
  compareControl.groups.length=0;
  byId('detail-pair').replaceChildren();
  schedule();
});
for(const dataset of ['Redwood','Synthetic']){
  const id=dataset.toLowerCase(),grid=byId(id+'-grid');
  const ctrl=controller(id+'-controls',dataset+' comparisons');
  const header=make('div','matrix-header');
  header.append(make('span','corner','Scene'));
  methodNames.forEach(name=>header.append(make('span',name==='Ours'?'our-label':'',name)));
  grid.append(header);
  for(const row of CLOUDS.filter(r=>r.dataset===dataset)){
    const group=groupFor(ctrl,row);
    const line=make('div','matrix-row');
    const title=button('expand','Compare methods on '+row.label,()=>showDetail(group),'scene');
    title.prepend(make('span','',row.label));
    line.append(title);
    grid.append(line);
    row.clouds.forEach((c,i)=>{
      const holder=make('div','cell');
      holder.append(make('span','mobile-label'+(i===5?' our-label':''),c.name));
      line.append(holder);
      mount(group,i,holder,'cell');
    });
    const more=button('expand','Enlarge '+row.label,()=>showDetail(group),'more');
    more.append(make('span','','Compare'));
    line.append(more);
  }
}
reduced.addEventListener('change',e=>{if(e.matches)controllers.forEach(c=>setPlayback(c,false));});


detail.querySelector('.close').addEventListener('click',()=>detail.close());
detail.addEventListener('click',e=>{
  if(e.target!==detail)return;
  const bounds=detail.getBoundingClientRect();
  if(e.clientX<bounds.left || e.clientX>bounds.right || e.clientY<bounds.top || e.clientY>bounds.bottom)detail.close();
});
detail.addEventListener('close',schedule);

const datasetButtons=document.querySelectorAll('[data-dataset]');
const tableHead=byId('metric-head');
const tableBody=byId('metric-body');
let active='Redwood';

function showMetrics(){
  const scenes=Object.entries(METRICS.datasets[active].scenes);
  const indices=[0,1];
  tableHead.replaceChildren();
  const header=make('tr');
  const methodHeader=make('th','','Method');
  methodHeader.scope='col';
  header.append(methodHeader);
  for(const [scene] of scenes){
    const th=make('th','scene-head',scene);
    th.scope='col';
    header.append(th);
  }
  tableHead.append(header);
  tableBody.replaceChildren();

  for(const method of METRICS.methods){
    const row=make('tr',method==='Ours'?'ours':'');
    const name=make('th','',method);
    name.scope='row';
    row.append(name);
    for(const [scene] of scenes){
      const cell=make('td','metric-pair');
      const objectValues=METRICS.datasets[active].scenes[scene];
      for(const metricIndex of indices){
        const candidates=METRICS.methods.map(candidate=>objectValues[candidate][metricIndex]);
        const best=Math.min(...candidates);
        const value=objectValues[method][metricIndex];
        if(metricIndex!==indices[0])cell.append(make('span','slash','/'));
        cell.append(make(value===best?'strong':'span','score',value.toFixed(2)));
      }
      row.append(cell);
    }
    tableBody.append(row);
  }

  byId('table-name').textContent=active+' object-level UCD and UHD results';
  byId('metric-note').textContent='UCD × 10⁴ / UHD × 10². Lower is better. Bold marks the best score for each object.';
}

function selectDataset(name){
  active=name;
  for(const button of datasetButtons)button.setAttribute('aria-pressed',String(button.dataset.dataset===name));
  showMetrics();
}

for(const button of datasetButtons)button.addEventListener('click',()=>selectDataset(button.dataset.dataset));
selectDataset(active);
})();
