import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export const colours = [0xd9a268, 0x69b8ae, 0xa69acb];
export const smooth = v => { v = Math.max(0,Math.min(1,v)); return v*v*(3-2*v); };
export const ramp = (t,a,b) => smooth((t-a)/(b-a));
export const random = seed => { let s = seed; return () => { s = (Math.imul(s,1664525)+1013904223)>>>0; return s/4294967296; }; };
const contactMaterial = new THREE.ShaderMaterial({
  transparent:true,depthWrite:false,
  uniforms:{colour:{value:new THREE.Color(0x536171)}},
  vertexShader:'varying vec2 vUv; void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:'varying vec2 vUv; uniform vec3 colour; void main(){float d=length((vUv-.5)*2.);float a=(1.-smoothstep(.05,1.,d))*.10;gl_FragColor=vec4(colour,a);}',
});
export function contactShadow(width=1.15,depth=1.05){
  const mesh=new THREE.Mesh(new THREE.PlaneGeometry(width,depth),contactMaterial);
  mesh.rotation.x=-Math.PI/2;mesh.position.y=.065;return mesh;
}
const noise = (x,y) => {
  const hash = (a,b) => { let n = Math.imul(a,374761393)+Math.imul(b,668265263); n = Math.imul(n^(n>>>13),1274126177); return ((n^(n>>>16))>>>0)/4294967295; };
  const a=Math.floor(x),b=Math.floor(y),u=smooth(x-a),v=smooth(y-b);
  return THREE.MathUtils.lerp(THREE.MathUtils.lerp(hash(a,b),hash(a+1,b),u),THREE.MathUtils.lerp(hash(a,b+1),hash(a+1,b+1),u),v);
};
export function elevation(x,z) {
  // Decorative centimetre-scale relief on walkable tiles, never slope physics.
  const outer = ramp(Math.max(Math.abs(x),Math.abs(z)),9,19);
  return (noise(x*.44+44,z*.44+21)-.5)*.10 + (noise(x*1.8+77,z*1.8+33)-.5)*.025
    + outer*(noise(x*.17+5,z*.17+9)*2.8-.9);
}

export function surfaceTextures() {
  const size=1024, canvas=document.createElement('canvas'); canvas.width=canvas.height=size;
  const ctx=canvas.getContext('2d'), data=ctx.createImageData(size,size), rng=random(5801);
  for(let y=0;y<size;y++) for(let x=0;x<size;x++) {
    const broad=noise(x/95,y/95)*32, medium=noise(x/19+13,y/19+91)*24, fine=noise(x/3.6+4,y/3.6+21)*17;
    const n=96+broad+medium+fine+rng()*21;
    const k=(y*size+x)*4; data.data[k]=n;data.data[k+1]=n;data.data[k+2]=n;data.data[k+3]=255;
  }
  ctx.putImageData(data,0,0);
  // Small impact pits add fine relief to the repeating regolith map.
  for(let i=0;i<105;i++) {
    const x=rng()*size,y=rng()*size,r=2+rng()*17;
    const g=ctx.createRadialGradient(x-r*.17,y-r*.2,r*.1,x,y,r);
    g.addColorStop(0,'#44444430');g.addColorStop(.62,'#3b3b3b14');g.addColorStop(.84,'#dfdfdf25');g.addColorStop(1,'#99999900');
    ctx.fillStyle=g;ctx.fillRect(x-r,y-r,r*2,r*2);
  }
  const albedo=new THREE.CanvasTexture(canvas);albedo.colorSpace=THREE.SRGBColorSpace;albedo.wrapS=albedo.wrapT=THREE.RepeatWrapping;albedo.repeat.set(16,16);albedo.anisotropy=8;
  const bump=new THREE.CanvasTexture(canvas);bump.wrapS=bump.wrapT=THREE.RepeatWrapping;bump.repeat.set(16,16);bump.anisotropy=8;
  const panel=document.createElement('canvas');panel.width=256;panel.height=256;const p=panel.getContext('2d');
  p.fillStyle='#111d31';p.fillRect(0,0,256,256);
  for(let x=0;x<4;x++) for(let y=0;y<8;y++) { p.fillStyle=`hsl(${220+rng()*12},29%,${15+rng()*9}%)`;p.fillRect(x*64+3,y*32+2,58,27);p.fillStyle='#a4a2ad66';p.fillRect(x*64+18,y*32+2,1,27);p.fillRect(x*64+45,y*32+2,1,27); }
  const solar=new THREE.CanvasTexture(panel);solar.colorSpace=THREE.SRGBColorSpace;solar.anisotropy=8;
  const foilCanvas=document.createElement('canvas');foilCanvas.width=foilCanvas.height=256;
  const foilContext=foilCanvas.getContext('2d'),foilData=foilContext.createImageData(256,256);
  for(let y=0;y<256;y++)for(let x=0;x<256;x++){
    const crease=Math.sin(x*.12+noise(x*.04,y*.04)*12)*Math.sin(y*.09+x*.025);
    const shade=128+crease*26+noise(x*.25,y*.25)*12,k=(y*256+x)*4;
    foilData.data[k]=foilData.data[k+1]=foilData.data[k+2]=shade;foilData.data[k+3]=255;
  }
  foilContext.putImageData(foilData,0,0);
  const foilBump=new THREE.CanvasTexture(foilCanvas);foilBump.wrapS=foilBump.wrapT=THREE.RepeatWrapping;
  const ready=new Promise(resolve=>{
    new THREE.TextureLoader().load(`${import.meta.env.BASE_URL}images/regolith.png`,loaded=>{
      // The generated bitmap has different dimensions from the immediate
      // procedural fallback, so discard the earlier immutable GPU allocation.
      albedo.dispose();bump.dispose();
      albedo.image=loaded.image;bump.image=loaded.image;
      albedo.repeat.set(32,32);bump.repeat.set(32,32);
      albedo.needsUpdate=bump.needsUpdate=true;loaded.dispose();resolve('generated');
    },undefined,()=>resolve('procedural-fallback'));
  });
  return {albedo,bump,solar,foilBump,ready};
}

export function makeModels(textures) {
  const m={
    white:new THREE.MeshStandardMaterial({color:0xe5e7e5,metalness:.22,roughness:.38}),
    metal:new THREE.MeshStandardMaterial({color:0xc5cdd1,metalness:.88,roughness:.29}),
    dark:new THREE.MeshStandardMaterial({color:0x303942,metalness:.5,roughness:.52}),
    wheel:new THREE.MeshStandardMaterial({color:0x56616a,metalness:.7,roughness:.58}),
    foil:new THREE.MeshStandardMaterial({color:0xc9a568,metalness:.78,roughness:.43,bumpMap:textures.foilBump,bumpScale:.006}),
    solar:new THREE.MeshPhysicalMaterial({color:0xb6c8e2,map:textures.solar,metalness:.38,roughness:.32,clearcoat:.35,clearcoatRoughness:.3}),
    lens:new THREE.MeshPhysicalMaterial({color:0x111c22,metalness:.9,roughness:.08,clearcoat:1}),
  };
  const mesh=(geo,mat,parent,pos=[0,0,0])=>{const o=new THREE.Mesh(geo,mat);o.position.set(...pos);o.castShadow=o.receiveShadow=true;parent.add(o);return o;};
  const box=(s,mat,p,pos)=>mesh(Math.min(...s)>.05?new RoundedBoxGeometry(...s,2,.015):new THREE.BoxGeometry(...s),mat,p,pos);
  function rod(a,b,r,mat,parent) { const from=new THREE.Vector3(...a),to=new THREE.Vector3(...b),d=to.clone().sub(from); const o=mesh(new THREE.CylinderGeometry(r,r,d.length(),8),mat,parent,from.add(to).multiplyScalar(.5).toArray());o.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),d.normalize());return o; }
  function rover(colour) {
    const root=new THREE.Group(), body=new THREE.Group();root.add(body);const wheels=[];
    root.add(contactShadow());
    box([.52,.22,.68],m.foil,body,[0,.38,0]);box([.58,.045,.72],m.white,body,[0,.51,0]);
    box([.54,.045,.70],new THREE.MeshStandardMaterial({color:colour,metalness:.4,roughness:.4}),body,[0,.468,0]);
    box([.44,.06,.53],m.dark,body,[0,.25,0]);
    for(const x of [-.38,.38]) for(const z of [-.25,.25]) {
      rod([x*.45,.34,z],[x,.21,z],.024,m.metal,body);
      const w=new THREE.Group();w.position.set(x,.2,z);body.add(w);wheels.push(w);
      const tire=mesh(new THREE.CylinderGeometry(.185,.185,.12,32,1,true),m.wheel,w);tire.rotation.z=Math.PI/2;
      for(const side of [-1,1]) {const rim=mesh(new THREE.TorusGeometry(.17,.012,6,32),m.metal,w,[side*.06,0,0]);rim.rotation.y=Math.PI/2;}
      const hub=mesh(new THREE.CylinderGeometry(.057,.057,.13,16),m.metal,w);hub.rotation.z=Math.PI/2;
      const treads=new THREE.InstancedMesh(new THREE.BoxGeometry(.14,.018,.028),m.metal,18);const dummy=new THREE.Object3D();
      for(let i=0;i<18;i++){const a=i*Math.PI/9;dummy.position.set(0,Math.cos(a)*.186,Math.sin(a)*.186);dummy.rotation.x=a;dummy.updateMatrix();treads.setMatrixAt(i,dummy.matrix);}treads.castShadow=true;w.add(treads);
      for(let i=0;i<6;i++){const a=i*Math.PI/3;rod([.066,0,0],[.066,Math.cos(a)*.16,Math.sin(a)*.16],.006,m.metal,w);}
    }
    for(const x of [-.31,.31]) {
      box([.38,.025,.66],m.metal,body,[x,.546,0]);box([.35,.008,.63],m.solar,body,[x,.563,0]);
    }
    rod([0,.52,-.24],[0,.97,-.24],.023,m.white,body);
    box([.24,.12,.13],m.white,body,[0,1.01,-.24]);
    for(const x of [-.071,.071]) {const tube=mesh(new THREE.CylinderGeometry(.037,.037,.045,16),m.dark,body,[x,1.01,-.32]);tube.rotation.x=Math.PI/2;mesh(new THREE.SphereGeometry(.029,12,10),m.lens,body,[x,1.01,-.346]);}
    rod([.19,.52,.24],[.19,1.05,.24],.009,m.metal,body);
    mesh(new THREE.SphereGeometry(.027,12,8),new THREE.MeshStandardMaterial({color:colour,emissive:colour,emissiveIntensity:.6}),body,[.19,1.06,.24]);
    const identity=new THREE.MeshStandardMaterial({color:colour,emissive:colour,emissiveIntensity:.16,roughness:.65});
    box([.09,.016,.48],identity,body,[0,.576,.04]);
    // Small bolts and thermal blanket seams retain detail in close shots.
    for(const x of [-.23,.23]) for(const z of [-.29,.29]) mesh(new THREE.SphereGeometry(.012,6,6),m.metal,body,[x,.53,z]);
    return {root,body,wheels};
  }
  function lander() {
    const root=new THREE.Group();root.add(contactShadow(1.4,1.3));mesh(new THREE.CylinderGeometry(.30,.40,.6,8),m.foil,root,[0,.63,0]);box([.66,.06,.63],m.white,root,[0,.95,0]);
    for(const x of [-1,1])for(const z of [-1,1]) {rod([x*.28,.71,z*.26],[x*.44,.06,z*.43],.022,m.metal,root);rod([x*.3,.47,z*.3],[x*.44,.06,z*.43],.013,m.metal,root);const pad=mesh(new THREE.CylinderGeometry(.11,.14,.025,12),m.metal,root,[x*.44,.04,z*.43]);pad.rotation.x=.04;}
    rod([0,.96,0],[0,1.37,0],.018,m.white,root);const dish=mesh(new THREE.SphereGeometry(.23,24,12,0,Math.PI*2,0,.95),m.white,root,[0,1.39,0]);dish.rotation.z=-.55;
    rod([0,1.37,0],[.11,1.62,0],.009,m.metal,root);mesh(new THREE.SphereGeometry(.025,8,8),m.dark,root,[.11,1.62,0]);
    for(const x of [-.45,.45]) {box([.35,.02,.62],m.solar,root,[x,.98,0]);}
    return root;
  }
  return {rover,lander,materials:m};
}
