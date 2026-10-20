import * as THREE from 'three';
import { storyboard, sampleStory } from './storyboard.js';
import { colours, surfaceTextures, makeModels, elevation, random, smooth, ramp } from './lunar-assets.js';
import { directions, key, visibleCells, clearLine, canContact, touchesCell } from './rules.js';

const V = (x,y,z) => new THREE.Vector3(x,y,z);
const lerp = THREE.MathUtils.lerp;
const assembly = ['grid','surface','hazards','points','lander','rovers'];

export class LunarCinema {
  constructor(host) {
    this.host=host; this.scene=new THREE.Scene();this.scene.background=new THREE.Color(0x030406);
    this.scene.fog=new THREE.FogExp2(0x08090b,.012);
    this.renderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance'});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));this.renderer.outputColorSpace=THREE.SRGBColorSpace;
    this.renderer.toneMapping=THREE.ACESFilmicToneMapping;this.renderer.toneMappingExposure=1.08;
    // High, soft light gives short pale shadows and leaves the grid readable.
    this.renderer.shadowMap.enabled=true;this.renderer.shadowMap.type=THREE.VSMShadowMap;
    // Reflected regolith makes the shaded metal readable against a black sky.
    const envCanvas=document.createElement('canvas');envCanvas.width=256;envCanvas.height=128;const ec=envCanvas.getContext('2d'),gradient=ec.createLinearGradient(0,0,0,128);
    gradient.addColorStop(0,'#192330');gradient.addColorStop(.3,'#7d8b9a');gradient.addColorStop(.48,'#e4e7e7');gradient.addColorStop(.52,'#b5b3ad');gradient.addColorStop(1,'#777d83');ec.fillStyle=gradient;ec.fillRect(0,0,256,128);
    for(const [x,y,r]of[[42,43,38],[198,55,27]]){
      const reflection=ec.createRadialGradient(x,y,0,x,y,r);reflection.addColorStop(0,'#ffffffd9');reflection.addColorStop(1,'#ffffff00');ec.fillStyle=reflection;ec.fillRect(x-r,y-r,r*2,r*2);
    }
    const env=new THREE.CanvasTexture(envCanvas);env.colorSpace=THREE.SRGBColorSpace;env.mapping=THREE.EquirectangularReflectionMapping;
    const pmrem=new THREE.PMREMGenerator(this.renderer);this.scene.environment=pmrem.fromEquirectangular(env).texture;this.scene.environmentIntensity=.9;env.dispose();pmrem.dispose();
    host.append(this.renderer.domElement);
    this.camera=new THREE.PerspectiveCamera(43,1,.05,180);this.camera.position.set(0,18,16);this.target=V(0,0,0);
    this.scene.add(new THREE.HemisphereLight(0xe6eef8,0xa39c91,1.1));
    this.scene.add(new THREE.AmbientLight(0xe8edf1,.16));
    this.sun=new THREE.DirectionalLight(0xfff4e5,2.6);this.sun.position.set(-8,28,6);this.sun.castShadow=true;this.sun.shadow.intensity=.22;
    this.sun.shadow.mapSize.set(2048,2048);this.sun.shadow.radius=3.5;this.sun.shadow.blurSamples=8;
    Object.assign(this.sun.shadow.camera,{left:-18,right:18,top:18,bottom:-18,near:.1,far:75});this.sun.shadow.normalBias=.025;this.sun.shadow.bias=-.0002;this.scene.add(this.sun);
    this.textures=surfaceTextures();this.models=makeModels(this.textures);
    // Independent storage avoids reusing the fallback's smaller GPU allocation.
    this.rockTexture=new THREE.Texture();this.rockTexture.colorSpace=THREE.SRGBColorSpace;this.rockTexture.wrapS=this.rockTexture.wrapT=THREE.RepeatWrapping;this.rockTexture.repeat.set(2,2);this.rockTexture.anisotropy=8;
    this.staticGroup=new THREE.Group();this.dynamicGroup=new THREE.Group();this.effects=new THREE.Group();
    this.scene.add(this.staticGroup,this.dynamicGroup,this.effects);
    this.makeGround();this.rovers=colours.map(c=>this.models.rover(c));this.rovers.forEach(r=>this.dynamicGroup.add(r.root));
    this.lander=this.models.lander();this.dynamicGroup.add(this.lander);
    this.makeEffects();
    this.resizeObserver=new ResizeObserver(()=>this.resize());this.resizeObserver.observe(host);this.resize();
    this.textures.ready.then(result=>{this.rockTexture.image=this.textures.albedo.image;this.rockTexture.needsUpdate=true;this.host.dataset.material=result;if(this.chapter)this.render(this.lastTime||0,this.lastTransitionProgress??1);});
  }
  resize(){const w=this.host.clientWidth,h=this.host.clientHeight;this.renderer.setSize(w,h,false);this.camera.aspect=w/h;this.camera.updateProjectionMatrix();}
  coord(x,y,height=0){const p=V(x-this.map.width/2+.5,0,this.map.height/2-y-.5);p.y=elevation(p.x,p.z)+height;return p;}
  makeGround(){
    const geometry=new THREE.PlaneGeometry(95,95,220,220);geometry.rotateX(-Math.PI/2);const p=geometry.attributes.position;
    for(let i=0;i<p.count;i++)p.setY(i,elevation(p.getX(i),p.getZ(i)));geometry.computeVertexNormals();
    this.maskData=new Uint8Array(16*16*4).fill(255);this.mask=new THREE.DataTexture(this.maskData,16,16,THREE.RGBAFormat);this.mask.needsUpdate=true;
    this.uniforms={uKnowledge:{value:this.mask},uFog:{value:0},uGridSize:{value:new THREE.Vector2(16,16)}};
    this.groundMat=new THREE.MeshStandardMaterial({color:0xbdbbb7,map:this.textures.albedo,bumpMap:this.textures.bump,bumpScale:.010,roughness:.97});
    this.groundMat.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,this.uniforms);
      shader.vertexShader='varying vec3 vTerrain;\n'+shader.vertexShader;
      shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvTerrain=position;');
      shader.fragmentShader='varying vec3 vTerrain; uniform sampler2D uKnowledge; uniform float uFog; uniform vec2 uGridSize;\n'+shader.fragmentShader;
      shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
        vec2 cell=vec2(vTerrain.x+uGridSize.x*.5,uGridSize.y*.5-vTerrain.z);
        vec2 uv=(floor(cell)+.5)/16.;
        float k=texture2D(uKnowledge,uv).r;
        if(cell.x<0.||cell.y<0.||cell.x>=uGridSize.x||cell.y>=uGridSize.y)k=0.;
        diffuseColor.rgb*=mix(1.,.055+.945*k,uFog);`);
    };
    this.ground=new THREE.Mesh(geometry,this.groundMat);this.ground.receiveShadow=true;this.scene.add(this.ground);
    const rng=random(41),rockGeo=new THREE.DodecahedronGeometry(1,0),rockMat=new THREE.MeshStandardMaterial({color:0x717982,roughness:1,flatShading:true});
    this.gravel=new THREE.InstancedMesh(rockGeo,rockMat,500);const dummy=new THREE.Object3D();
    for(let i=0;i<500;i++){const x=(rng()-.5)*70,z=(rng()-.5)*70,s=.012+rng()*.04;dummy.position.set(x,elevation(x,z)+s*.18,z);dummy.rotation.set(rng()*3,rng()*6,rng()*3);dummy.scale.set(s,s*(.3+rng()*.6),s*(.7+rng()));dummy.updateMatrix();this.gravel.setMatrixAt(i,dummy.matrix);}this.gravel.receiveShadow=true;this.scene.add(this.gravel);
    // Far craters break up the horizon, without creating extra blocked tiles.
    this.craters=new THREE.Group();this.scene.add(this.craters);
    for(const [x,z,r]of[[-19,-17,4.2],[22,-11,3.4],[-17,16,2.8],[7,-25,5.5],[27,21,4.7]]){
      const g=new THREE.RingGeometry(r*.6,r*1.25,64,5);g.rotateX(-Math.PI/2);const a=g.attributes.position;
      for(let i=0;i<a.count;i++){const xx=a.getX(i),zz=a.getZ(i),d=Math.hypot(xx,zz)/r; a.setY(i,elevation(xx+x,zz+z)+Math.exp(-(((d-.98)/.15)**2))*r*.1);a.setX(i,xx+x);a.setZ(i,zz+z);}g.computeVertexNormals();
      const crater=new THREE.Mesh(g,this.groundMat);crater.receiveShadow=true;this.craters.add(crater);
    }
  }
  makeEffects(){
    this.glowMat=new THREE.MeshBasicMaterial({color:0x70b9a4,transparent:true,opacity:.28,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-2});
    this.memoryMat=new THREE.MeshBasicMaterial({color:0x62988f,transparent:true,opacity:.10,depthWrite:false});
    this.blockMat=new THREE.MeshBasicMaterial({color:0xf38c68,transparent:true,opacity:.25,depthWrite:false});
    this.hiddenMat=new THREE.MeshBasicMaterial({color:0x887896,transparent:true,opacity:.30,depthWrite:false});
    const geom=new THREE.PlaneGeometry(.94,.94);geom.rotateX(-Math.PI/2);this.tiles=[];
    for(let i=0;i<256;i++){const tile=new THREE.Mesh(geom,this.glowMat);tile.visible=false;this.effects.add(tile);this.tiles.push(tile);}
    this.ring=new THREE.Mesh(new THREE.RingGeometry(.56,.58,64),new THREE.MeshBasicMaterial({color:0x94ded5,transparent:true,opacity:.8,side:THREE.DoubleSide,depthWrite:false}));this.ring.rotation.x=-Math.PI/2;this.effects.add(this.ring);
    this.destination=new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([V(-.46,0,-.46),V(.46,0,-.46),V(.46,0,.46),V(-.46,0,.46)]),new THREE.LineBasicMaterial({color:0xe4d9b5,transparent:true,opacity:.7}));this.effects.add(this.destination);
    this.paths=[];
    for(let i=0;i<65;i++){const line=new THREE.Line(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:i<3?0x9fddd3:0x7ec5c0,transparent:true,opacity:.7,depthTest:false}));line.frustumCulled=false;this.effects.add(line);this.paths.push(line);}
    this.packet=new THREE.Group();this.packetCubes=[];
    for(let i=0;i<16;i++){const cube=new THREE.Mesh(new THREE.BoxGeometry(.075,.025,.075),new THREE.MeshBasicMaterial({color:0xa9eee2}));cube.position.set((i%4-1.5)*.095,0,(Math.floor(i/4)-1.5)*.095);this.packet.add(cube);this.packetCubes.push(cube);}this.effects.add(this.packet);
    this.halo=new THREE.Mesh(new THREE.RingGeometry(.1,.12,48),new THREE.MeshBasicMaterial({color:0xc8f9e8,transparent:true,opacity:.8,side:THREE.DoubleSide,depthWrite:false}));this.halo.rotation.x=-Math.PI/2;this.effects.add(this.halo);
    this.turnArc=new THREE.Line(new THREE.BufferGeometry().setFromPoints(Array.from({length:41},(_,i)=>V(Math.sin(i/40*Math.PI/2)*.76,.15,-Math.cos(i/40*Math.PI/2)*.76))),new THREE.LineBasicMaterial({color:0xf3ddb4}));this.effects.add(this.turnArc);
  }
  setChapter(chapter,instant=false){
    this.chapter=chapter;this.name=chapter.id;this.story=storyboard(this.name);this.map=this.story.map;
    this.uniforms.uGridSize.value.set(this.map.width,this.map.height);
    const sig=JSON.stringify([this.map.width,this.map.height,this.map.hazards,this.map.pois]);
    if(sig!==this.mapSignature){this.buildMap();this.mapSignature=sig;}
    this.lander.position.copy(this.coord(...this.map.lander));
    this.transitionFrom=instant?null:{position:this.camera.position.clone(),target:this.target.clone()};
  }
  buildMap(){
    const geometries=new Set();this.staticGroup.traverse(o=>{if(o.geometry)geometries.add(o.geometry);});geometries.forEach(g=>g.dispose());this.staticGroup.clear();
    const positions=[];
    for(let x=0;x<=this.map.width;x++)for(let y=0;y<this.map.height;y++){const a=this.coord(x-.5,y-.5,.075),b=this.coord(x-.5,y+.5,.075);positions.push(...a.toArray(),...b.toArray());}
    for(let y=0;y<=this.map.height;y++)for(let x=0;x<this.map.width;x++){const a=this.coord(x-.5,y-.5,.075),b=this.coord(x+.5,y-.5,.075);positions.push(...a.toArray(),...b.toArray());}
    const gridGeo=new THREE.BufferGeometry();gridGeo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    this.grid=new THREE.LineSegments(gridGeo,new THREE.LineBasicMaterial({color:0xaaa99f,transparent:true,opacity:.16,depthWrite:false}));this.staticGroup.add(this.grid);
    this.hazards=[];this.pois=[];
    const rng=random(231),rockMaterial=new THREE.MeshStandardMaterial({color:0x8a8e94,map:this.rockTexture,roughness:.96,flatShading:true});
    for(const cell of this.map.hazards){const group=new THREE.Group();group.position.copy(this.coord(...cell));
      const footprint=new THREE.Mesh(new THREE.PlaneGeometry(.96,.96),new THREE.MeshBasicMaterial({color:0xb48b75,transparent:true,opacity:.08,depthWrite:false}));footprint.rotation.x=-Math.PI/2;footprint.position.y=.07;group.add(footprint);
      const outline=new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([V(-.47,.075,-.47),V(.47,.075,-.47),V(.47,.075,.47),V(-.47,.075,.47)]),new THREE.LineBasicMaterial({color:0xbaa18e,transparent:true,opacity:.25}));group.add(outline);
      for(let i=0;i<3;i++){const geo=new THREE.IcosahedronGeometry(.3+rng()*.09,1),points=geo.attributes.position;for(let j=0;j<points.count;j++){const x=points.getX(j),y=points.getY(j),z=points.getZ(j),f=1+.12*Math.sin(x*11+z*7)*Math.cos(y*9);points.setXYZ(j,x*f,y*f,z*f);}geo.computeVertexNormals();const rock=new THREE.Mesh(geo,rockMaterial);rock.castShadow=rock.receiveShadow=true;rock.position.set((rng()-.5)*.27,.16+i*.06,(rng()-.5)*.27);rock.rotation.set(rng(),rng()*6,rng());rock.scale.y=.7+rng()*.5;group.add(rock);}this.staticGroup.add(group);this.hazards.push({group,cell});}
    for(const cell of this.map.pois){const group=new THREE.Group();group.position.copy(this.coord(...cell,.025));
      const patch=new THREE.Mesh(new THREE.CircleGeometry(.39,32),new THREE.MeshStandardMaterial({color:0x999087,map:this.rockTexture,roughness:1,transparent:true,opacity:.65}));patch.rotation.x=-Math.PI/2;group.add(patch);
      for(let i=0;i<7;i++){const mineral=new THREE.Mesh(new THREE.DodecahedronGeometry(.04+rng()*.045,0),new THREE.MeshStandardMaterial({color:0xada082,roughness:.9,metalness:.05}));mineral.position.set((rng()-.5)*.6,.025,(rng()-.5)*.6);mineral.rotation.set(rng()*3,rng()*3,rng()*3);group.add(mineral);}
      const marker=new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([V(0,.10,-.22),V(.22,.1,0),V(0,.1,.22),V(-.22,.1,0)]),new THREE.LineBasicMaterial({color:0xe9be79,transparent:true,opacity:.65}));group.add(marker);this.staticGroup.add(group);this.pois.push({group,cell});}
  }
  line(index,points,colour=0x9fddd3,opacity=.7){
    const line=this.paths[index];line.visible=true;let attr=line.geometry.getAttribute('position');
    if(!attr||attr.count!==points.length){attr=new THREE.Float32BufferAttribute(new Float32Array(points.length*3),3);line.geometry.setAttribute('position',attr);}
    points.forEach((p,i)=>attr.setXYZ(i,p.x,p.y,p.z));attr.needsUpdate=true;line.material.color.setHex(colour);line.material.opacity=opacity;return line;
  }
  arc(a,b){return new THREE.QuadraticBezierCurve3(a.clone(),a.clone().add(b).multiplyScalar(.5).add(V(0,1.6,0)),b.clone());}
  shot(t,sample,transitionProgress=1){
    const name=this.name,u=t/this.chapter.duration,r0=this.rovers[0].root.position.clone(),lander=this.lander.position.clone();
    let target=V(0,0,0),offset=V(10,15,17),fov=43;
    const at=(x,y,o)=>{target=this.coord(x,y,.2);offset=V(...o);};
    if(name==='grid'){offset=V(0,25,.001);fov=42;}
    if(name==='surface'){offset=V(lerp(.01,10,ramp(t,0,17)),lerp(25,10,ramp(t,0,17)),lerp(.01,12,ramp(t,0,17)));}
    if(name==='hazards')at(6,6,[5-u,7,8-u]);
    if(name==='points')at(4.7,2.6,[2.6,4.3,4.8-u]);
    if(name==='lander')at(1,1,[2.6+u*2,2.5+u*2,3.6+u*2]);
    if(name==='rovers'||name==='assumptions'){
      at(1,1.6,[Math.sin(u*.65+.2)*6,4.5,Math.cos(u*.65+.2)*6]);
      if(name==='rovers'){
        const i=Math.min(2,Math.floor(t/5)),previous=Math.max(0,i-1),handoff=i===0?1:ramp(t,i*5,i*5+1.2),wide=ramp(t,14,19);
        const close=this.rovers[previous].root.position.clone().lerp(this.rovers[i].root.position,handoff);
        target=close.lerp(target,wide);offset=V(2.1,1.6,2.7).lerp(offset,wide);
      }
    }
    if(name==='credit'){target=r0.clone().lerp(lander,ramp(t,12,21)*.55);offset=V(3.1,4.1+u*2,4.7);}
    if(['sight-block','view','occlusion','peers'].includes(name)){at(5.5,5.1,[0,name==='peers'?12:10.5,.001]);}
    if(name==='peers'){const zoom=ramp(t,19,27);at(7.5,lerp(9,7,zoom),[0,lerp(12,22,zoom),.001]);}
    if(name==='collisions')at(5,3,[0,8,.001]);
    if(name==='radio-block')at(6,3.9,[1.5,9,6]);
    if(name==='boundaries'){target=lander.clone().add(V(.5,.1,0));offset=V(3.2,3.2,4.3);}
    if(['forward','turns','actions'].includes(name)){target=r0.clone().add(V(0,.15,-.35));offset=V(lerp(2.2,.1,ramp(t,0,12)),lerp(5,8,ramp(t,0,12)),lerp(5,.5,ramp(t,0,12)));}
    if(['private-map','perspective'].includes(name)){target=r0.clone().add(V(0,0,-1.5));offset=V(.01,name==='perspective'?8.3:10,1.1);}
    if(name==='packet'){target=this.coord(7,3,.3);offset=V(3,7,9);}
    if(name==='mission-memory'){target=lander.clone();offset=V(3,6,6);}
    if(['question','relay'].includes(name)){target=this.coord(5.5,3,.2);offset=V(1,10,10);if(name==='relay'&&t>20){target.lerp(lander,.38*ramp(t,20,29));offset=V(2,8,9);}}
    if(['reward','training','comparison','risks','evaluation'].includes(name)){target=V(0,0,0);offset=V(4,11,13);if(name==='evaluation'&&t>68)offset=V(lerp(4,13,ramp(t,68,85)),lerp(11,8,ramp(t,68,85)),lerp(13,18,ramp(t,68,85)));}
    if(this.camera.aspect<1)offset.multiplyScalar(1.3);
    const position=target.clone().add(offset);
    if(this.transitionFrom&&transitionProgress<1){position.lerp(this.transitionFrom.position,1-transitionProgress);target.lerp(this.transitionFrom.target,1-transitionProgress);}
    this.target.copy(target);this.camera.position.copy(position);this.camera.fov=fov;this.camera.lookAt(target);this.camera.updateProjectionMatrix();
  }
  render(t,transitionProgress=1){
    this.lastTime=t;this.lastTransitionProgress=transitionProgress;
    const name=this.name,sample=sampleStory(this.story,t),{active,fraction,shown}=sample;
    this.paths.forEach(p=>p.visible=false);this.tiles.forEach(m=>m.visible=false);this.packet.visible=false;this.halo.visible=false;this.destination.visible=false;this.turnArc.visible=false;this.ring.visible=false;
    const stage=assembly.indexOf(name),isAssembly=stage>=0;
    this.ground.visible=name!=='grid';this.gravel.visible=!['grid','perspective','private-map'].includes(name);this.craters.visible=name!=='grid';
    this.groundMat.transparent=name==='surface';this.groundMat.opacity=name==='surface'?ramp(t,0,6):1;
    this.grid.visible=true;this.grid.material.color.setHex(name==='grid'?0xb2ced6:0x536d81);this.grid.material.opacity=name==='grid'?.7:isAssembly?.35:['perspective','private-map'].includes(name)?.22:.34;
    this.grid.geometry.setDrawRange(0,name==='grid'?Math.floor(ramp(t,0,9)*this.grid.geometry.attributes.position.count/2)*2:Infinity);
    const fog=['perspective','private-map'].includes(name);this.uniforms.uFog.value=fog?ramp(t,0,3):0;
    this.maskData.fill(0);const actor=shown.rovers[0],known=actor.known,current=new Set(actor.visible.map(key));
    for(const [k]of known){const [x,y]=k.split(',').map(Number);const i=(y*16+x)*4;this.maskData[i]=current.has(k)?255:100;this.maskData[i+3]=255;}this.mask.needsUpdate=true;
    this.hazards.forEach(({group,cell},i)=>{const a=name==='hazards'?ramp(t,i*.22,i*.22+1.4):1;group.visible=(!isAssembly||stage>=2)&&(!fog||known.has(key(cell)));group.scale.setScalar(Math.max(.001,a));});
    this.pois.forEach(({group,cell},i)=>{group.visible=(!isAssembly||stage>=3)&&(!fog||known.has(key(cell)));group.scale.setScalar(name==='points'?Math.max(.001,ramp(t,i*.4,i*.4+1.6)):1);});
    this.lander.visible=(!isAssembly||stage>=4)&&!(name==='rovers'&&t<16);this.lander.scale.setScalar(name==='lander'?Math.max(.001,ramp(t,0,2)):name==='rovers'?Math.max(.001,ramp(t,16,18)):1);
    shown.rovers.forEach((r,i)=>{
      const model=this.rovers[i],before=active?.frame.before.rovers[i]||r,after=active?.frame.after.rovers[i]||r,a=smooth(fraction);
      const from=this.coord(before.x,before.y),to=this.coord(after.x,after.y);model.root.position.copy(from).lerp(to,a);
      const action=active?.frame.actions[i];let angle=(after.heading-before.heading+4)%4;if(angle===3)angle=-1;
      model.root.rotation.y=-(before.heading+angle*a)*Math.PI/2;
      const moving=before.x!==after.x||before.y!==after.y;
      model.wheels.forEach(w=>w.rotation.x=moving?-a*5.4:0);model.body.rotation.z=moving?Math.sin(a*Math.PI*6)*.008:0;
      if(active&&fraction<1&&action==='forward'&&after.result!=='moved'){const d=directions[before.heading];model.root.position.add(V(d[0],0,-d[1]).multiplyScalar(Math.sin(a*Math.PI)*.11));}
      const isolate=['view','forward','turns','occlusion','sight-block'].includes(name);
      model.root.visible=(!isAssembly||stage>=5)&&(!isolate||i===0)&&(!fog||i===0||current.has(key([r.x,r.y])));
      if(i===0&&['forward','turns','actions','perspective','boundaries','collisions'].includes(name)){
        this.ring.visible=true;this.ring.position.copy(model.root.position).add(V(0,.09,0));
        if(active&&fraction<1&&action==='forward'){
          const d=directions[before.heading];this.destination.visible=true;this.destination.position.copy(this.coord(before.x+d[0],before.y+d[1],.11));this.destination.material.color.setHex(after.result==='moved'?0xdedec2:0xf28a68);
        }
        if(active&&fraction<1&&['left','right'].includes(action)){this.turnArc.visible=true;this.turnArc.position.copy(model.root.position);this.turnArc.rotation.y=-before.heading*Math.PI/2+(action==='left'?Math.PI/2:0);}
      }
    });
    if(['view','forward','turns','occlusion','sight-block'].includes(name))this.lander.visible=false;
    const showSight=['sight-block','view','occlusion','peers','private-map','perspective'].includes(name);
    if(showSight){
      let cells=actor.visible;
      if(name==='view'&&t<23){const d=directions[actor.heading],rows=Math.floor(Math.max(0,t-2)/4);cells=cells.filter(([x,y])=>(x-actor.x)*d[0]+(y-actor.y)*d[1]<=rows);}
      cells.forEach(([x,y],i)=>{const tile=this.tiles[i];tile.visible=true;tile.position.copy(this.coord(x,y,.075));tile.material=this.glowMat;});
      if(['occlusion','sight-block'].includes(name)){
        const candidates=visibleCells([actor.x,actor.y],directions[actor.heading],this.map.width,this.map.height,[]);let i=3;
        let shadowIndex=cells.length;
        candidates.filter(cell=>!current.has(key(cell))).forEach(([x,y])=>{const tile=this.tiles[shadowIndex++];tile.visible=true;tile.position.copy(this.coord(x,y,.078));tile.material=this.hiddenMat;});
        for(const cell of candidates.slice(1)){
          if(i>=this.paths.length)break;const clear=clearLine([actor.x,actor.y],cell,this.map.hazards);
          if(name==='sight-block'&&clear)continue;
          let end=this.coord(...cell,.09);
          if(!clear){const blocks=this.map.hazards.filter(([x,y])=>touchesCell([actor.x,actor.y],cell,x,y)).sort((a,b)=>Math.hypot(a[0]-actor.x,a[1]-actor.y)-Math.hypot(b[0]-actor.x,b[1]-actor.y));if(blocks.length)end=this.coord(...blocks[0],.24);}
          this.line(i++,[this.coord(actor.x,actor.y,.25),end],clear?0x327f72:0xb96853,clear?.75:.9);
        }
      }
    }
    if(name==='rovers'){
      [this.map.lander,...this.map.rovers].forEach(([x,y],i)=>{const tile=this.tiles[i];tile.visible=t>17;tile.position.copy(this.coord(x,y,.08));tile.material=this.glowMat;});
    }
    if(name==='radio-block'){
      const a=this.rovers[0].root.position.clone().add(V(0,.9,0)),b=this.rovers[1].root.position.clone().add(V(0,.9,0));
      const okay=canContact([actor.x,actor.y],[shown.rovers[1].x,shown.rovers[1].y],this.map.hazards);
      const end=okay?b:this.coord(6,4,.55);this.line(0,[a,end],okay?0x9de5d1:0xef8e70,.85);
      this.halo.visible=true;this.halo.position.copy(end);this.halo.scale.setScalar(1+(Math.sin(t*2)+1)*.5);this.halo.material.color.setHex(okay?0x9de5d1:0xef8e70);
    }
    if(name==='peers'&&t>20){
      const corners=[[actor.x-6,actor.y-6],[actor.x+6,actor.y-6],[actor.x+6,actor.y+6],[actor.x-6,actor.y+6],[actor.x-6,actor.y-6]].map(([x,y])=>this.coord(x,y,.10));this.line(0,corners,0x9bd3c5,.55);
    }
    if(['question','comparison'].includes(name)&&t<13){
      this.line(1,[[9,4],[9,3],[8,3],[7,3],[6,3],[5,3],[4,3],[3,3],[3,2],[2,2]].map(p=>this.coord(...p,.11)),0xeec48d,.8);
    }
    if(active&&fraction<1){
      active.frame.transfers.forEach((transfer,i)=>{
        if(i>2)return;let a=this.rovers[transfer.sender].root.position.clone().add(V(0,.9,0)),b=(transfer.recipient==='L'?this.lander:this.rovers[Number(transfer.recipient)].root).position.clone().add(V(0,transfer.recipient==='L'?1.2:.9,0));
        if(name==='perspective'){
          // A contact list reveals eligibility, not a hidden peer's position.
          const sender=shown.rovers[transfer.sender],receiver=transfer.recipient==='L'?null:shown.rovers[Number(transfer.recipient)];
          if(transfer.sender!==0&&!current.has(key([sender.x,sender.y])))a=this.rovers[0].root.position.clone().add(V(0,1.8,-1.1));
          if(receiver&&transfer.recipient!=='0'&&!current.has(key([receiver.x,receiver.y])))b=this.rovers[0].root.position.clone().add(V(0,1.8,-1.1));
        }
        const curve=this.arc(a,b);this.line(i,curve.getPoints(60),colours[transfer.sender],.65);
        if(i===0){this.packet.visible=true;this.packet.position.copy(curve.getPoint(fraction));this.packet.rotation.y=t*.3;this.packetCubes.forEach((cube,k)=>cube.visible=k<transfer.packet.length);}
      });
    }
    if(active&&fraction>=1&&t<active.at+active.length+3&&active.frame.transfers.length){
      const transfer=active.frame.transfers[0],p=(transfer.recipient==='L'?this.lander:this.rovers[Number(transfer.recipient)].root).position;
      this.halo.visible=true;this.halo.position.copy(p).add(V(0,.10,0));this.halo.scale.setScalar(1+(t-active.at-active.length)*.5);this.halo.material.color.setHex(0xa9e8d4);this.halo.material.opacity=Math.max(0,.8-(t-active.at-active.length)*.25);
    }
    this.shot(t,sample,transitionProgress);this.renderer.render(this.scene,this.camera);
    return {...sample,map:this.map,positions:this.rovers.map(r=>r.root.position.clone()),camera:this.camera};
  }
}
