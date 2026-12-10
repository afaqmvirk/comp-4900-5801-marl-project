import * as THREE from 'three';
import { storyboard, sampleStory } from './proposal-storyboard.js';
import { colours, surfaceTextures, makeModels, elevation, random, smooth, ramp } from './lunar-assets.js';
import { directions, key, visibleCells, clearLine, canContact, touchesCell } from './proposal-rules.js';
import { stroke, setStrokePoints } from './lunar-lines.js';
import { cue, visualState, sceneAt, optionalCue } from './proposal-timeline.js';
import { focusState, attentionLevels, receptionEmphasis } from './proposal-focus.js';

const V = (x,y,z) => new THREE.Vector3(x,y,z);
const lerp = THREE.MathUtils.lerp;
const assembly = ['grid','surface','hazards','points','lander','rovers'];
const revealedPath=(points,fraction)=>{
  const progress=Math.min(points.length-1,Math.max(.001,fraction)*(points.length-1)),end=Math.min(points.length-2,Math.floor(progress));
  return [...points.slice(0,end+1),points[end].clone().lerp(points[end+1],Math.min(1,progress-end))];
};

export class LunarCinema {
  constructor(host) {
    this.host=host; this.scene=new THREE.Scene();this.scene.background=new THREE.Color(0x030406);
    this.scene.fog=new THREE.FogExp2(0x08090b,.012);
    this.renderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance'});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));this.renderer.outputColorSpace=THREE.SRGBColorSpace;
    this.renderer.toneMapping=THREE.ACESFilmicToneMapping;this.renderer.toneMappingExposure=1.07;
    // Directional lunar light, with enough fill to retain detail in shade.
    this.renderer.shadowMap.enabled=true;this.renderer.shadowMap.type=THREE.VSMShadowMap;
    // Reflected regolith makes the shaded metal readable against a black sky.
    const envCanvas=document.createElement('canvas');envCanvas.width=256;envCanvas.height=128;const ec=envCanvas.getContext('2d'),gradient=ec.createLinearGradient(0,0,0,128);
    gradient.addColorStop(0,'#030407');gradient.addColorStop(.48,'#141820');gradient.addColorStop(.52,'#9a9c9e');gradient.addColorStop(1,'#626568');ec.fillStyle=gradient;ec.fillRect(0,0,256,128);
    for(const [x,y,r]of[[42,43,38],[198,55,27]]){
      const reflection=ec.createRadialGradient(x,y,0,x,y,r);reflection.addColorStop(0,'#9aa8bd30');reflection.addColorStop(1,'#ffffff00');ec.fillStyle=reflection;ec.fillRect(x-r,y-r,r*2,r*2);
    }
    const env=new THREE.CanvasTexture(envCanvas);env.colorSpace=THREE.SRGBColorSpace;env.mapping=THREE.EquirectangularReflectionMapping;
    const pmrem=new THREE.PMREMGenerator(this.renderer);this.scene.environment=pmrem.fromEquirectangular(env).texture;this.scene.environmentIntensity=.85;env.dispose();pmrem.dispose();
    host.append(this.renderer.domElement);
    this.camera=new THREE.PerspectiveCamera(43,1,.05,180);this.camera.position.set(0,18,16);this.target=V(0,0,0);
    this.scene.add(new THREE.HemisphereLight(0xcbd8ed,0x565659,.65));
    this.scene.add(new THREE.AmbientLight(0xbecbdf,.055));
    this.sun=new THREE.DirectionalLight(0xfafaff,3.4);this.sun.position.set(-16,17,-10);this.sun.castShadow=true;this.sun.shadow.intensity=.82;
    this.sun.shadow.mapSize.set(2048,2048);this.sun.shadow.radius=2.2;this.sun.shadow.blurSamples=8;
    Object.assign(this.sun.shadow.camera,{left:-18,right:18,top:18,bottom:-18,near:.1,far:75});this.sun.shadow.normalBias=.025;this.sun.shadow.bias=-.0002;this.scene.add(this.sun);
    this.textures=surfaceTextures();this.models=makeModels(this.textures);
    // Independent storage avoids reusing the fallback's smaller GPU allocation.
    this.rockTexture=new THREE.Texture();this.rockTexture.colorSpace=THREE.SRGBColorSpace;this.rockTexture.wrapS=this.rockTexture.wrapT=THREE.RepeatWrapping;this.rockTexture.repeat.set(2,2);this.rockTexture.anisotropy=8;
    this.staticGroup=new THREE.Group();this.dynamicGroup=new THREE.Group();this.effects=new THREE.Group();
    this.scene.add(this.staticGroup,this.dynamicGroup,this.effects);
    this.makeGround();this.rovers=colours.map(c=>this.models.rover(c));this.rovers.forEach(r=>this.dynamicGroup.add(r.root));
    this.lander=this.models.lander();this.dynamicGroup.add(this.lander);
    // Model factories share metal materials. Give each subject its own copies
    // so directing attention cannot change another rover or the lander.
    this.subjectMaterials=[...this.rovers.map(r=>r.root),this.lander].map(root=>{
      const copies=new Map();root.traverse(mesh=>{if(!mesh.material)return;
        const copy=material=>{if(!copies.has(material)){const clone=material.clone();clone.userData.baseColour=clone.color?.clone();clone.userData.baseEmissive=clone.emissive?.clone();copies.set(material,clone);}return copies.get(material);};
        mesh.material=Array.isArray(mesh.material)?mesh.material.map(copy):copy(mesh.material);
      });return [...copies.values()];
    });
    this.makeEffects();
    this.resizeObserver=new ResizeObserver(()=>this.resize());this.resizeObserver.observe(host);this.resize();
    this.textures.ready.then(result=>{this.rockTexture.image=this.textures.albedo.image;this.rockTexture.needsUpdate=true;this.host.dataset.material=result;if(this.chapter)this.render(this.lastTime||0,this.lastTransitionProgress??1);});
  }
  resize(){const w=this.host.clientWidth,h=this.host.clientHeight;if(w===this.renderWidth&&h===this.renderHeight)return;this.renderWidth=w;this.renderHeight=h;this.renderer.setSize(w,h,false);this.camera.aspect=w/h;this.camera.updateProjectionMatrix();}
  coord(x,y,height=0){const p=V(x-this.map.width/2+.5,0,this.map.height/2-y-.5);p.y=elevation(p.x,p.z)+height;return p;}
  makeGround(){
    const geometry=new THREE.PlaneGeometry(95,95,220,220);geometry.rotateX(-Math.PI/2);const p=geometry.attributes.position;
    for(let i=0;i<p.count;i++)p.setY(i,elevation(p.getX(i),p.getZ(i)));geometry.computeVertexNormals();
    this.maskData=new Uint8Array(16*16*4).fill(255);this.mask=new THREE.DataTexture(this.maskData,16,16,THREE.RGBAFormat);this.mask.needsUpdate=true;
    this.uniforms={uKnowledge:{value:this.mask},uFog:{value:0},uGridSize:{value:new THREE.Vector2(16,16)}};
    this.groundMat=new THREE.MeshStandardMaterial({color:0x9b9fa6,map:this.textures.albedo,bumpMap:this.textures.bump,bumpScale:.012,roughness:.97});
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
    const glowCanvas=document.createElement('canvas');glowCanvas.width=glowCanvas.height=128;
    const glowContext=glowCanvas.getContext('2d'),radial=glowContext.createRadialGradient(64,64,0,64,64,64);
    radial.addColorStop(0,'#ffffffee');radial.addColorStop(.16,'#ffffffb0');radial.addColorStop(.42,'#ffffff38');radial.addColorStop(1,'#ffffff00');
    glowContext.fillStyle=radial;glowContext.fillRect(0,0,128,128);this.beaconTexture=new THREE.CanvasTexture(glowCanvas);
    this.glowMat=new THREE.MeshBasicMaterial({color:0x70b9a4,transparent:true,opacity:.36,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-2});
    this.memoryMat=new THREE.MeshBasicMaterial({color:0x62988f,transparent:true,opacity:.10,depthWrite:false});
    this.blockMat=new THREE.MeshBasicMaterial({color:0xf38c68,transparent:true,opacity:.25,depthWrite:false});
    this.hiddenMat=new THREE.MeshBasicMaterial({color:0x887896,transparent:true,opacity:.30,depthWrite:false});
    const geom=new THREE.PlaneGeometry(.94,.94);geom.rotateX(-Math.PI/2);this.tiles=[];
    for(let i=0;i<256;i++){const tile=new THREE.Mesh(geom,this.glowMat);tile.visible=false;this.effects.add(tile);this.tiles.push(tile);}
    this.ring=new THREE.Mesh(new THREE.RingGeometry(.56,.58,64),new THREE.MeshBasicMaterial({color:0x94ded5,transparent:true,opacity:.8,side:THREE.DoubleSide,depthWrite:false}));this.ring.rotation.x=-Math.PI/2;this.effects.add(this.ring);
    this.destination=stroke([V(-.46,0,-.46),V(.46,0,-.46),V(.46,0,.46),V(-.46,0,.46),V(-.46,0,-.46)],{colour:0xe4d9b5,width:3,opacity:.9});this.effects.add(this.destination);
    this.paths=[];
    for(let i=0;i<65;i++){const line=stroke([V(0,0,0),V(0,0,.001)],{colour:i<3?0x9fddd3:0x7ec5c0,width:i<3?4:3,opacity:.85});this.effects.add(line);this.paths.push(line);}
    this.packet=new THREE.Group();this.packetCubes=[];
    for(let i=0;i<16;i++){const cube=new THREE.Mesh(new THREE.BoxGeometry(.075,.025,.075),new THREE.MeshBasicMaterial({color:0xa9eee2}));cube.position.set((i%4-1.5)*.095,0,(Math.floor(i/4)-1.5)*.095);this.packet.add(cube);this.packetCubes.push(cube);}this.effects.add(this.packet);
    this.halo=new THREE.Mesh(new THREE.RingGeometry(.1,.12,48),new THREE.MeshBasicMaterial({color:0xc8f9e8,transparent:true,opacity:.8,side:THREE.DoubleSide,depthWrite:false}));this.halo.rotation.x=-Math.PI/2;this.effects.add(this.halo);
    this.turnArc=stroke(Array.from({length:41},(_,i)=>V(Math.sin(i/40*Math.PI/2)*.76,.15,-Math.cos(i/40*Math.PI/2)*.76)),{colour:0xf3ddb4,width:3.5});this.effects.add(this.turnArc);
  }
  setChapter(chapter,instant=false){
    this.chapter=chapter;this.name=chapter.scene||chapter.id;this.story=storyboard(chapter.id);this.map=this.story.map;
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
    const gridPoints=[];for(let i=0;i<positions.length;i+=3)gridPoints.push(V(...positions.slice(i,i+3)));
    this.grid=stroke(gridPoints,{colour:0xf4f5f3,width:2.4,opacity:.62,depthTest:true,segments:true});this.gridSegments=positions.length/6;this.staticGroup.add(this.grid);
    this.hazards=[];this.pois=[];
    const rng=random(231),rockMaterial=new THREE.MeshStandardMaterial({color:0x92969c,map:this.rockTexture,bumpMap:this.rockTexture,bumpScale:.012,roughness:.96});
    for(const cell of this.map.hazards){const group=new THREE.Group();group.position.copy(this.coord(...cell));
      const footprint=new THREE.Mesh(new THREE.PlaneGeometry(.96,.96),new THREE.MeshBasicMaterial({color:0xb48b75,transparent:true,opacity:.08,depthWrite:false}));footprint.rotation.x=-Math.PI/2;footprint.position.y=.07;group.add(footprint);
      const outline=stroke([V(-.47,.075,-.47),V(.47,.075,-.47),V(.47,.075,.47),V(-.47,.075,.47),V(-.47,.075,-.47)],{colour:0xbaa18e,width:1.8,opacity:.3,depthTest:true});group.add(outline);
      for(let i=0;i<3;i++){const geo=new THREE.SphereGeometry(.3+rng()*.09,20,14),points=geo.attributes.position;for(let j=0;j<points.count;j++){const x=points.getX(j),y=points.getY(j),z=points.getZ(j),f=1+.16*Math.sin(x*13+z*7)*Math.cos(y*9-x*3);points.setXYZ(j,x*f,y*f,z*f);}geo.computeVertexNormals();const rock=new THREE.Mesh(geo,rockMaterial);rock.castShadow=rock.receiveShadow=true;rock.position.set((rng()-.5)*.27,.16+i*.06,(rng()-.5)*.27);rock.rotation.set(rng(),rng()*6,rng());rock.scale.y=.7+rng()*.5;group.add(rock);}this.staticGroup.add(group);this.hazards.push({group,cell});}
    for(const cell of this.map.pois){const group=new THREE.Group();group.position.copy(this.coord(...cell,.025));
      const patch=new THREE.Mesh(new THREE.CircleGeometry(.36,32),new THREE.MeshStandardMaterial({color:0x776c57,map:this.rockTexture,roughness:.9,transparent:true,opacity:.45}));patch.rotation.x=-Math.PI/2;group.add(patch);
      for(let i=0;i<5;i++){const mineral=new THREE.Mesh(new THREE.IcosahedronGeometry(.045+rng()*.035,0),new THREE.MeshStandardMaterial({color:i%2?0x8b7953:0x777c81,roughness:.65,metalness:.45}));mineral.position.set((rng()-.5)*.53,.035,(rng()-.5)*.53);mineral.rotation.set(rng()*3,rng()*3,rng()*3);group.add(mineral);}
      const beacon=new THREE.Group();beacon.position.y=.72;group.add(beacon);
      const core=new THREE.Mesh(new THREE.IcosahedronGeometry(.115,0),new THREE.MeshPhysicalMaterial({color:0xcdb690,emissive:0xffb761,emissiveIntensity:.85,metalness:.4,roughness:.28,clearcoat:.4,flatShading:true}));beacon.add(core);
      const glow=new THREE.Sprite(new THREE.SpriteMaterial({map:this.beaconTexture,color:0xffbc6b,transparent:true,opacity:.5,depthWrite:false,blending:THREE.AdditiveBlending,toneMapped:false}));glow.scale.set(.74,.74,1);beacon.add(glow);
      const orbit=new THREE.Mesh(new THREE.TorusGeometry(.19,.007,6,48),new THREE.MeshBasicMaterial({color:0xf4d296,transparent:true,opacity:.6,toneMapped:false}));orbit.rotation.x=.6;beacon.add(orbit);
      const pool=new THREE.Mesh(new THREE.PlaneGeometry(.85,.85),new THREE.MeshBasicMaterial({map:this.beaconTexture,color:0xf6bc58,transparent:true,opacity:.28,depthWrite:false,blending:THREE.AdditiveBlending}));pool.rotation.x=-Math.PI/2;pool.position.y=.065;group.add(pool);
      this.staticGroup.add(group);this.pois.push({group,cell,beacon,core,orbit});}
  }
  line(index,points,colour=0x9fddd3,opacity=.7){
    const line=this.paths[index];line.visible=true;setStrokePoints(line,points);line.material.color.setHex(colour);line.material.opacity=opacity;return line;
  }
  arc(a,b){return new THREE.QuadraticBezierCurve3(a.clone(),a.clone().add(b).multiplyScalar(.5).add(V(0,1.6,0)),b.clone());}
  shot(t,sample,transitionProgress=1){
    const phase=sceneAt(this.chapter,t),name=phase.scene,phaseTime=t-phase.at,u=phaseTime/Math.max(1,this.chapter.duration-phase.at),r0=this.rovers[0].root.position.clone(),lander=this.lander.position.clone();
    let target=V(0,0,0),offset=V(10,15,17),fov=43;
    const at=(x,y,o)=>{target=this.coord(x,y,.2);offset=V(...o);};
    if(name==='grid'){offset=V(0,25,.001);fov=42;}
    if(name==='world'){
      const ownView=ramp(t,cue(name,'Each rover has')-.5,cue(name,'Each rover has')+1.5);
      target.lerp(r0.clone().add(V(0,0,-2).applyAxisAngle(V(0,1,0),this.rovers[0].root.rotation.y)),ownView);
      offset=V(8,19,20).lerp(V(0,16,.001),ownView);
    }
    if(name==='surface'){
      const descend=ramp(phaseTime,0,10),inspect=ramp(phaseTime,5,11)*(1-ramp(phaseTime,15,22));
      target.lerp(this.coord(1,1,.15),inspect*.64);
      offset=V(.01,25,.001).lerp(V(8.5,12,13.5),descend);offset.x+=Math.sin(phaseTime*.07)*.8;
    }
    if(name==='hazards'){
      at(6,6,[4.7- Math.sin(phaseTime*.065)*.8,7,7.8]);
      const reveal=ramp(phaseTime,0,2);target.lerp(V(0,0,0),1-reveal);offset.lerp(V(9,12,13),1-reveal);
    }
    if(name==='points'){
      at(4.7,2.6,[2.6+Math.sin(phaseTime*.12)*.35,4.3,4.8-phaseTime*.035]);
      const reveal=ramp(phaseTime,0,1.8);target.lerp(this.coord(6,6,.2),1-reveal);offset.lerp(V(4.2,7,7.8),1-reveal);
    }
    if(name==='lander'){
      at(1,1,[2.6+phaseTime*.055,2.5+phaseTime*.035,3.6+phaseTime*.045]);
      const reveal=ramp(phaseTime,0,1.8);target.lerp(this.coord(4.7,2.6,.2),1-reveal);offset.lerp(V(2.6,4.3,4.4),1-reveal);
    }
    if(name==='rovers'||name==='assumptions'){
      at(1,1.6,[Math.sin(u*.65+.2)*6,4.5,Math.cos(u*.65+.2)*6]);
      if(name==='rovers'){
        const focus=focusState(this.chapter.id,t),close=focus.target!==null;
        const centre=this.rovers.reduce((sum,r)=>sum.add(r.root.position),V(0,0,0)).multiplyScalar(1/3);
        target=close?this.rovers[focus.target].root.position.clone():centre.lerp(lander,.2).add(V(0,.2,0));
        offset=close?V(.45,8,2.2):V(2.2+Math.sin(phaseTime*.07)*.6,9.5,7);
        const reveal=ramp(phaseTime,0,2);if(!close){target.lerp(lander,1-reveal);offset.lerp(V(3.1,3,4),1-reveal);}
      }
    }
    if(name==='credit'){target=r0.clone().lerp(lander,ramp(t,12,21)*.55);offset=V(3.1,4.1+u*2,4.7);}
    if(['sight-block','view','occlusion','peers'].includes(name)){at(5.5,5.1,[0,name==='peers'?12:10.5,.001]);}
    if(['view','occlusion','sight-block'].includes(name)){target=r0.clone().add(V(0,0,-2).applyAxisAngle(V(0,1,0),this.rovers[0].root.rotation.y));offset=V(0,16,.001);}
    if(name==='peers'){
      const start=cue(name,'For the radio range'),zoom=ramp(t,start,start+4);
      target=r0.clone().add(V(0,0,-2).applyAxisAngle(V(0,1,0),this.rovers[0].root.rotation.y)).lerp(this.coord(7,7,.2),zoom);
      offset=V(0,lerp(16,22,zoom),.001);
    }
    if(name==='collisions'){target=this.coord(5, this.chapter.id==='forward'?5:3,.2);offset=V(0,8,.001);}
    if(name==='radio-block')at(6,3.9,[1.5,9,6]);
    if(name==='boundaries'){target=lander.clone().add(V(.5,.1,0));offset=V(3.2,3.2,4.3);}
    if(['forward','turns','actions'].includes(name)){target=r0.clone().add(V(0,.15,-.35));offset=V(lerp(2.2,.1,ramp(t,0,12)),lerp(5,8,ramp(t,0,12)),lerp(5,.5,ramp(t,0,12)));}
    if(['private-map','perspective'].includes(name)){
      target=r0.clone().add(V(0,0,-1.5));offset=V(.01,13,1.1);
      if(name==='perspective'){
        const incoming=receptionEmphasis(name,t,this.story),pull=ramp(t,cue(name,'A contact list'),cue(name,'A contact list')+2);
        if(incoming.records.length){const centre=incoming.records.reduce((sum,r)=>sum.add(this.coord(r.x,r.y)),V(0,0,0)).multiplyScalar(1/incoming.records.length);target.lerp(r0.clone().lerp(centre,.55),pull);offset.y=lerp(13,17,pull);}
      }
    }
    if(name==='packet'){target=this.coord(7,3,.3);offset=V(3,7,9);}
    if(name==='mission-memory'){target=lander.clone();offset=V(3,6,6);}
    if(['question','relay'].includes(name)){
      const explorer=this.rovers[1].root.position.clone(),wide=this.chapter.id==='question'?ramp(t,0,5):1;
      target=explorer.lerp(this.coord(5.5,3,.2),wide);offset=V(1,6.2,6.2).lerp(V(1,10,10),wide);
      if(name==='relay'&&t>20){target.lerp(lander,.38*ramp(t,20,29));offset.lerp(V(2,8,9),ramp(t,20,25));}
    }
    if(name==='motivation'){
      const explore=ramp(t,0,10),deliver=ramp(t,17,24),centre=this.rovers.reduce((sum,r)=>sum.add(r.root.position),V(0,0,0)).multiplyScalar(1/3);
      target=centre.lerp(lander,deliver*.65).add(V(0,.2,0));
      offset=V(3.8,6.8,8.2).lerp(V(5.2,11,12.5),explore).lerp(V(3.3,7.2,8.8),deliver);
    }
    if(['reward','training','comparison','risks','evaluation'].includes(name)){target=V(0,0,0);offset=V(4,11,13);if(name==='evaluation'&&t>68)offset=V(lerp(4,13,ramp(t,68,85)),lerp(11,8,ramp(t,68,85)),lerp(13,18,ramp(t,68,85)));}
    if(['question','packet','relay','lander','credit'].includes(name))offset.multiplyScalar(1.12);
    if(this.chapter.visualMode==='conclusion'){target=this.coord(5.5,3.5,.15);offset=V(3+u*3,10+u*2,12+u*3);}
    // A restrained deterministic dolly keeps long spoken holds alive. It is
    // camera motion only; tile positions and remembered information stay exact.
    if(!['grid','view','occlusion','sight-block','collisions','forward','turns','actions','private-map','perspective'].includes(name)){
      offset.x+=Math.sin(t*.075)*.32;offset.z+=Math.sin(t*.055)*.22;
    }
    if(this.camera.aspect<1)offset.multiplyScalar(1.3);
    const position=target.clone().add(offset);
    if(this.transitionFrom&&transitionProgress<1){position.lerp(this.transitionFrom.position,1-transitionProgress);target.lerp(this.transitionFrom.target,1-transitionProgress);}
    this.target.copy(target);this.camera.position.copy(position);this.camera.fov=fov;this.camera.lookAt(target);
    // Leave the right-hand teaching panel clear without moving any grid state.
    if(!this.chapter.memoryLayout&&!this.chapter.visualMode&&['question','packet','relay','lander','credit'].includes(name)&&this.camera.aspect>1.4)this.camera.setViewOffset(this.host.clientWidth,this.host.clientHeight,this.host.clientWidth*.14,0,this.host.clientWidth,this.host.clientHeight);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }
  render(t,transitionProgress=1){
    this.lastTime=t;this.lastTransitionProgress=transitionProgress;
    const phase=sceneAt(this.chapter,t),name=phase.scene,phaseTime=t-phase.at,sample=sampleStory(this.story,t),{active,fraction,shown}=sample,sightStops=[],clearSightEnds=[],focus=focusState(this.chapter.id,t);
    let radioEnd=null,radioOkay=false;
    this.paths.forEach(p=>p.visible=false);this.tiles.forEach(m=>{m.visible=false;m.rotation.y=0;});this.packet.visible=false;this.halo.visible=false;this.halo.material.opacity=.8;this.destination.visible=false;this.turnArc.visible=false;this.ring.visible=false;
    this.memoryMat.opacity=.10;this.ring.material.color.setHex(0x94ded5);
    const stage=assembly.indexOf(name),isAssembly=stage>=0;
    this.ground.visible=name!=='grid';this.gravel.visible=!['grid','perspective','private-map'].includes(name);this.craters.visible=name!=='grid';
    this.groundMat.opacity=name==='surface'?ramp(t,0,6):1;
    const groundTransparent=this.groundMat.opacity<1;
    if(this.groundMat.transparent!==groundTransparent){this.groundMat.transparent=groundTransparent;this.groundMat.needsUpdate=true;}
    const teaching=['sight-block','view','occlusion','peers','private-map','perspective','packet','relay'].includes(name);
    this.grid.visible=true;this.grid.material.color.setHex(0xf4f5f3);this.grid.material.linewidth=name==='grid'?2.8:teaching?1.6:2.1;this.grid.material.opacity=name==='grid'?.9:teaching?.27:.5;
    this.groundMat.bumpScale=teaching?.007:.012;
    this.grid.geometry.instanceCount=['grid','surface'].includes(name)?Math.floor(ramp(phaseTime,0,9)*this.gridSegments):this.gridSegments;
    const fog=['perspective','private-map'].includes(name);this.uniforms.uFog.value=fog?ramp(t,0,3):0;
    this.maskData.fill(0);const actor=shown.rovers[0],known=actor.known,current=new Set(actor.visible.map(key));
    for(const [k]of known){const [x,y]=k.split(',').map(Number);const i=(y*16+x)*4;this.maskData[i]=current.has(k)?255:100;this.maskData[i+3]=255;}this.mask.needsUpdate=true;
    this.hazards.forEach(({group,cell},i)=>{
      const a=name==='hazards'?ramp(phaseTime,i*.22,i*.22+1.4):1;
      group.visible=(!isAssembly||stage>=2)&&(!fog||known.has(key(cell)));group.scale.setScalar(Math.max(.001,a));
      // A travelling outline picks out the cluster while the narrator describes
      // obstruction. The rocks themselves remain fixed on their blocked tiles.
      const pulse=name==='hazards'?(Math.sin(phaseTime*1.2-i*.6)+1)*.5:0;
      group.children[0].material.opacity=.08+pulse*.055;group.children[1].material.opacity=.3+pulse*.22;
    });
    this.pois.forEach(({group,cell,beacon,core,orbit},i)=>{group.visible=(!isAssembly||stage>=3)&&(!fog||known.has(key(cell)));group.scale.setScalar(name==='points'?Math.max(.001,ramp(phaseTime,i*.4,i*.4+1.6)):1);beacon.scale.setScalar(teaching?.62:1);beacon.position.y=.72+Math.sin(t*1.4+i*.8)*.065;core.rotation.set(t*.2,t*.35,0);orbit.rotation.z=t*.35;});
    this.lander.visible=(!isAssembly||stage>=4);this.lander.scale.setScalar(name==='lander'?Math.max(.001,ramp(phaseTime,0,2)):1);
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
      model.root.scale.setScalar(name==='rovers'?Math.max(.001,ramp(phaseTime,i*.25,i*.25+.8)):1);
      if(i===0&&['forward','turns','actions','perspective','boundaries','collisions'].includes(name)){
        this.ring.visible=true;this.ring.position.copy(model.root.position).add(V(0,.09,0));
        if(active&&fraction<1&&action==='forward'){
          const d=directions[before.heading];this.destination.visible=true;this.destination.position.copy(this.coord(before.x+d[0],before.y+d[1],.11));this.destination.material.color.setHex(after.result==='moved'?0xdedec2:0xf28a68);
        }
        if(active&&fraction<1&&['left','right'].includes(action)){this.turnArc.visible=true;this.turnArc.position.copy(model.root.position);this.turnArc.rotation.y=-before.heading*Math.PI/2+(action==='left'?Math.PI/2:0);}
      }
    });
    const brightness=[...attentionLevels(focus),focus.target==='L'||!focus.strength?1:.5];
    this.subjectMaterials.forEach((materials,i)=>materials.forEach(material=>{
      const level=brightness[i]**3;
      if(material.userData.baseColour)material.color.copy(material.userData.baseColour).multiplyScalar(level);
      if(material.userData.baseEmissive)material.emissive.copy(material.userData.baseEmissive).multiplyScalar(level);
      if('envMapIntensity' in material)material.envMapIntensity=level;
    }));
    if(focus.strength){
      const selected=focus.target==='L'?this.lander:this.rovers[focus.target].root;
      this.ring.visible=selected.visible;this.ring.position.copy(selected.position).add(V(0,.11,0));this.ring.scale.setScalar(focus.target==='L'?1.4:1.12);
      this.ring.material.color.setHex(focus.target==='L'?0xe4c48d:colours[focus.target]);this.ring.material.opacity=.95;
    }else this.ring.scale.setScalar(1);
    if(['view','forward','turns','occlusion','sight-block'].includes(name))this.lander.visible=false;
    const setupSight=this.chapter.id==='setup'&&name==='rovers'&&t>=optionalCue('setup','Beyond that',95);
    const showSight=['sight-block','view','occlusion','peers','private-map','perspective'].includes(name)||setupSight;
    if(showSight){
      let cells=actor.visible;
      if(name==='view'){const d=directions[actor.heading],rows=visualState(name,t).rows;cells=cells.filter(([x,y])=>(x-actor.x)*d[0]+(y-actor.y)*d[1]<=rows);}
      const action=active?.frame.actions[0],turning=active&&fraction<1&&['left','right'].includes(action)&&['view','peers'].includes(name);
      const angle=turning?(action==='left'?1:-1)*smooth(fraction)*Math.PI/2:0,origin=this.coord(actor.x,actor.y,.075);
      cells.forEach(([x,y],i)=>{const tile=this.tiles[i];tile.visible=true;tile.position.copy(this.coord(x,y,.075));tile.material=this.glowMat;if(turning){tile.position.sub(origin).applyAxisAngle(V(0,1,0),angle).add(origin);tile.rotation.y=angle;}});
      if(['occlusion','sight-block'].includes(name)){
        const candidates=visibleCells([actor.x,actor.y],directions[actor.heading],this.map.width,this.map.height,[]);let i=3;
        let shadowIndex=cells.length;
        candidates.filter(cell=>!current.has(key(cell))).forEach(([x,y])=>{const tile=this.tiles[shadowIndex++];tile.visible=true;tile.position.copy(this.coord(x,y,.078));tile.material=this.hiddenMat;});
        for(const cell of candidates.slice(1)){
          if(i>=this.paths.length)break;const clear=clearLine([actor.x,actor.y],cell,this.map.hazards);
          if(name==='sight-block'&&clear)continue;
          let end=this.coord(...cell,.09);
          if(!clear){const blocks=this.map.hazards.filter(([x,y])=>touchesCell([actor.x,actor.y],cell,x,y)).sort((a,b)=>Math.hypot(a[0]-actor.x,a[1]-actor.y)-Math.hypot(b[0]-actor.x,b[1]-actor.y));if(blocks.length)end=this.coord(...blocks[0],.24);}
          this.line(i++,[this.rovers[0].root.position.clone().add(V(0,.25,0)),end],clear?0x88d3bd:0xf1a78b,clear?.65:.95);
          if(!clear)sightStops.push(end);
          else {
            const original=this.story.initial.rovers[0];
            const originalFootprint=visibleCells([original.x,original.y],directions[original.heading],this.map.width,this.map.height,[]);
            if(originalFootprint.some(p=>key(p)===key(cell))&&!original.visible.some(p=>key(p)===key(cell))&&!this.map.hazards.some(p=>key(p)===key(cell)))clearSightEnds.push(end);
          }
        }
      }
    }
    if(name==='rovers'){
      // Four already known starting cells remain as landmarks as the rovers
      // depart. Never replace the current sensor footprint in this tile pool.
      [this.map.lander,...this.map.rovers].forEach(([x,y],i)=>{const tile=this.tiles[100+i];tile.visible=focus.target===null;tile.position.copy(this.coord(x,y,.08));tile.material=this.memoryMat;});
    }
    if(this.chapter.id==='setup'&&name==='surface'){
      const clearAt=optionalCue('setup','randomly placed lander',optionalCue('setup','clear three by three',8)),strength=ramp(t,clearAt-.7,clearAt+.7)*(1-ramp(t,clearAt+5,clearAt+8));
      if(strength>0){const [x,y]=this.map.lander;this.line(0,[[x-1.5,y-1.5],[x+1.5,y-1.5],[x+1.5,y+1.5],[x-1.5,y+1.5],[x-1.5,y-1.5]].map(p=>this.coord(...p,.1)),0x9fddd3,.85*strength);}
    }
    if(this.chapter.id==='motivation'){
      // Actual fresh discoveries spread out with the moving team, then travel
      // in full-map packets rather than a decorative radar sweep.
      const sensor=shown.rovers[t<11.8?1:0];
      sensor.visible.forEach(([x,y],i)=>{const tile=this.tiles[i];tile.visible=true;tile.position.copy(this.coord(x,y,.075));tile.material=this.glowMat;});
    }
    if(name==='radio-block'){
      const a=this.rovers[0].root.position.clone().add(V(0,.9,0)),b=this.rovers[1].root.position.clone().add(V(0,.9,0));
      const okay=canContact([actor.x,actor.y],[shown.rovers[1].x,shown.rovers[1].y],this.map.hazards);
      const end=okay?b:this.coord(6,4,.55);this.line(0,[a,end],okay?0x9de5d1:0xef8e70,.85);
      radioEnd=end;radioOkay=okay;
      this.halo.visible=true;this.halo.position.copy(end);this.halo.scale.setScalar(1+(Math.sin(t*2)+1)*.5);this.halo.material.color.setHex(okay?0x9de5d1:0xef8e70);
    }
    if(name==='peers'&&t>cue(name,'For the radio range')){
      const corners=[[actor.x-6,actor.y-6],[actor.x+6,actor.y-6],[actor.x+6,actor.y+6],[actor.x-6,actor.y+6],[actor.x-6,actor.y-6]].map(([x,y])=>this.coord(x,y,.10));this.line(0,corners,0x9bd3c5,.55);
    }
    if(name==='question'&&t>=cue(name,'It could drive')&&t<cue(name,'Or it could send')){
      this.line(1,[[9,4],[9,3],[8,3],[7,3]].map(p=>this.coord(...p,.11)),colours[1],.8);
    }
    if(active&&fraction<1){
      active.frame.transfers.forEach((transfer,i)=>{
        if(i>2)return;let a=this.rovers[transfer.sender].root.position.clone().add(V(0,.9,0)),b=(transfer.recipient==='L'?this.lander:this.rovers[Number(transfer.recipient)].root).position.clone().add(V(0,transfer.recipient==='L'?1.2:.9,0));
        if(['perspective','private-map'].includes(name)){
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
    const incoming=receptionEmphasis(name,t,this.story);
    if(incoming.strength>0){
      incoming.records.forEach((r,i)=>{const tile=this.tiles[160+i];tile.visible=true;tile.position.copy(this.coord(r.x,r.y,.1));tile.material=this.memoryMat;});
      this.memoryMat.opacity=(.35+.18*Math.sin(t*5))*incoming.strength;
    }
    if(this.chapter.id==='question'){
      const explorer=shown.rovers[1],origin=this.rovers[1].root.position.clone().add(V(0,.8,0));
      const blockers=this.map.hazards.filter(([x,y])=>touchesCell([explorer.x,explorer.y],this.map.lander,x,y)).sort((a,b)=>Math.hypot(a[0]-explorer.x,a[1]-explorer.y)-Math.hypot(b[0]-explorer.x,b[1]-explorer.y));
      if(blockers[0]){
        const end=this.coord(...blockers[0],.45);this.line(0,[origin,end],0xe89b82,.58+Math.sin(t*2)*.13);
        if(t<optionalCue('question','So what should',7)){
          this.halo.visible=true;this.halo.position.copy(end);this.halo.scale.setScalar(.6+(t*.6%1));this.halo.material.color.setHex(0xe89b82);this.halo.material.opacity=.75*(1-(t*.6%1));
        }
      }
      const relayAt=optionalCue('question','or should it send',10),returnAt=optionalCue('question','Should it travel',7);
      if(t>=returnAt&&t<relayAt){
        const route=[[9,4],[9,3],[9,2],[9,1],[8,1],[7,1],[6,1],[5,1],[4,1],[3,1],[2,1]].map(p=>this.coord(...p,.1));
        const traced=revealedPath(route,ramp(t,returnAt,Math.max(returnAt+.5,relayAt-.25)));
        this.line(1,traced,0x87cfc8,.8);this.destination.visible=true;this.destination.position.copy(traced.at(-1));this.destination.material.color.setHex(0x87cfc8);
      }
      if(t>=relayAt){
        const route=this.arc(origin,this.rovers[0].root.position.clone().add(V(0,.9,0))).getPoints(60);
        this.line(1,revealedPath(route,ramp(t,relayAt,relayAt+1.6)),0x87cfc8,.75);
      }
    }
    this.shot(t,sample,transitionProgress);this.renderer.render(this.scene,this.camera);
    return {...sample,map:this.map,positions:this.rovers.map(r=>r.root.position.clone()),camera:this.camera,sightStops,clearSightEnds,radioEnd,radioOkay,focus};
  }
}
