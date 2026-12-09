import * as T from 'three';

export const samples=[
 {name:'Torus Knot',kind:'Sculpture',color:'#f97824'},
 {name:'Fluted Vessel',kind:'Ceramic',color:'#72c9b0'},
 {name:'Twisted Column',kind:'Abstract',color:'#a49be0'}
];

export function sampleGeometry(index) {
 let geo;
 if(index===0){
   const steps=384, sides=56;
   geo=new T.TorusKnotGeometry(1,.43,steps,sides,2,3);
   const pos=geo.attributes.position,n=geo.attributes.normal;
   for(let row=0;row<=steps;row++)for(let col=0;col<=sides;col++){
     const i=row*(sides+1)+col, rib=.013*Math.cos(row/steps*Math.PI*2*96);
     pos.setXYZ(i,pos.getX(i)+rib*n.getX(i),pos.getY(i)+rib*n.getY(i),pos.getZ(i)+rib*n.getZ(i));
   }
   geo.rotateZ(.43);geo.rotateX(.18);
 }else{
   const points=[];
   const h=2.5;
   points.push(new T.Vector2(0,-h/2));
   for(let i=0;i<=80;i++){
    const t=i/80, radius=index===1?.54+.43*Math.sin(Math.PI*t)**1.5-.15*t:.66;
    points.push(new T.Vector2(radius,h*(t-.5)));
   }
   if(index===1){for(let i=80;i>=5;i--){const t=i/80;points.push(new T.Vector2(.46+.43*Math.sin(Math.PI*t)**1.5-.15*t,h*(t-.5)))}}
   points.push(new T.Vector2(0,index===1?-1.09:h/2));
   geo=new T.LatheGeometry(points,160);
   const p=geo.attributes.position;
   for(let i=0;i<p.count;i++){
    const x=p.getX(i),y=p.getY(i),z=p.getZ(i),a=Math.atan2(z,x);
    const r=index===1?1+.045*Math.cos(a*32):1/(Math.max(Math.abs(Math.cos(a-y*.67)),Math.abs(Math.sin(a-y*.67)))**.84);
    p.setXYZ(i,x*r,y,z*r);
   }
 }
 geo.computeVertexNormals();geo.center();geo.computeBoundingBox();
 const size=geo.boundingBox.getSize(new T.Vector3());geo.scale(3/Math.max(...size.toArray()),3/Math.max(...size.toArray()),3/Math.max(...size.toArray()));
 return geo;
}