'use client';
import {useEffect,useRef,useState} from 'react';
import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/examples/jsm/environments/RoomEnvironment.js';
import {sampleGeometry,samples} from '../lib/samples';
export default function Viewport({geometry,color,wire,grid,spin,reset,onThumbs,onZoom}){
 const host=useRef(null),api=useRef(null),[error,setError]=useState('');
 useEffect(()=>{
  let r;try{r=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true})}catch{setError('Enable WebGL in your browser to open the 3D viewport.');return}
  const el=host.current;r.setPixelRatio(Math.min(devicePixelRatio,2));el.appendChild(r.domElement);
  r.toneMapping=T.ACESFilmicToneMapping;r.toneMappingExposure=1.13;
  const s=new T.Scene();s.background=new T.Color('#191c20');s.fog=new T.FogExp2('#191c20',.069);
  const c=new T.PerspectiveCamera(33,1,.02,100);const control=new OrbitControls(c,r.domElement);
  control.enableDamping=true;control.minDistance=2.8;control.maxDistance=15;control.maxPolarAngle=Math.PI*.51;
  function home(){c.position.set(3.1,2.05,5.45);control.target.set(0,0,0);control.update()}
  home();const room=new RoomEnvironment(),pm=new T.PMREMGenerator(r),env=pm.fromScene(room,.04);s.environment=env.texture;room.dispose();pm.dispose();
  const light=new T.DirectionalLight(0xffebd9,2.5);light.position.set(-3,6,5);s.add(light);
  const mesh=new T.Mesh(undefined,new T.MeshStandardMaterial({roughness:.38,metalness:.12}));s.add(mesh);
  const floor=new T.GridHelper(80,170,'#444a52','#383d44');s.add(floor);
  const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=128;
  const ctx=shadowCanvas.getContext('2d'),grad=ctx.createRadialGradient(64,64,0,64,64,64);grad.addColorStop(0,'rgba(0,0,0,.75)');grad.addColorStop(1,'transparent');ctx.fillStyle=grad;ctx.fillRect(0,0,128,128);
  const shadowMap=new T.CanvasTexture(shadowCanvas),shadow=new T.Mesh(new T.PlaneGeometry(4.8,4.8),new T.MeshBasicMaterial({map:shadowMap,transparent:true,depthWrite:false}));shadow.rotation.x=-Math.PI/2;s.add(shadow);
  const thumbnails=[];r.setSize(200,150);c.aspect=4/3;c.updateProjectionMatrix();floor.visible=shadow.visible=false;s.background=new T.Color('#24272b');c.position.multiplyScalar(.93);
  for(let i=0;i<samples.length;i++){const g=sampleGeometry(i);mesh.geometry=g;mesh.material.color.set(samples[i].color);r.render(s,c);thumbnails.push(r.domElement.toDataURL('image/png'));g.dispose()}
  onThumbs(thumbnails);s.background=new T.Color('#191c20');floor.visible=shadow.visible=true;home();
  function fit(){const w=el.clientWidth,h=el.clientHeight;r.setSize(w,h);c.aspect=w/h;c.updateProjectionMatrix()}
  fit();const ro=new ResizeObserver(fit);ro.observe(el);
  api.current={mesh,floor,shadow,control,home};let frame;
  function paint(){frame=requestAnimationFrame(paint);control.update();r.render(s,c)}paint();
  const zoom=()=>onZoom(Math.round(100*6.59/c.position.distanceTo(control.target)));control.addEventListener('end',zoom);
  return()=>{cancelAnimationFrame(frame);ro.disconnect();control.dispose();env.dispose();[floor,shadow,mesh].forEach(o=>o.material.dispose());floor.geometry.dispose();shadow.geometry.dispose();shadowMap.dispose();r.dispose();el.replaceChildren();api.current=null};
 },[]);
 useEffect(()=>{if(!api.current||!geometry)return;const {mesh,floor,shadow,home}=api.current;mesh.geometry=geometry;mesh.material.color.set(geometry.attributes.color?'#ffffff':color);mesh.material.vertexColors=!!geometry.attributes.color;mesh.material.needsUpdate=true;geometry.computeBoundingBox();floor.position.y=geometry.boundingBox.min.y-.04;shadow.position.y=floor.position.y+.009;home();onZoom(100)},[geometry,color,reset]);
 useEffect(()=>{if(api.current){api.current.mesh.material.wireframe=wire;api.current.floor.visible=grid;api.current.control.autoRotate=spin}},[wire,grid,spin]);
 return <div ref={host} className="render-host">{error&&<p>{error}</p>}</div>
}