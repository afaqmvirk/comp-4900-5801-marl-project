import * as THREE from 'three';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

// Screen-space width stays readable from both the overhead and close cameras.
export function stroke(points,{colour=0xdce6df,width=3,opacity=.9,depthTest=false,segments=false}={}){
  const line=new LineSegments2(new LineSegmentsGeometry(),new LineMaterial({color:colour,linewidth:width,transparent:true,opacity,depthTest,depthWrite:false}));
  line.frustumCulled=false;line.userData.segments=segments;setStrokePoints(line,points);return line;
}

export function setStrokePoints(line,points){
  const segments=line.userData.segments,count=segments?points.length/2:points.length-1;
  let buffer=line.geometry.attributes.instanceStart?.data;
  if(!buffer||buffer.count!==count){
    line.geometry.dispose();line.geometry=new LineSegmentsGeometry();
    line.geometry.setPositions(new Float32Array(count*6));buffer=line.geometry.attributes.instanceStart.data;
    buffer.setUsage(THREE.DynamicDrawUsage);
  }
  for(let i=0;i<count;i++){
    const a=points[segments?i*2:i],b=points[segments?i*2+1:i+1];
    buffer.array.set([a.x,a.y,a.z,b.x,b.y,b.z],i*6);
  }
  buffer.needsUpdate=true;line.geometry.instanceCount=count;
  line.geometry.computeBoundingBox();line.geometry.computeBoundingSphere();
}
