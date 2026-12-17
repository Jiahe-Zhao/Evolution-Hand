import * as T from '/three.module.js'
const $=x=>document.querySelector(x),api=async(p,c)=>{let r=await fetch('/'+p,c?{method:'POST',body:JSON.stringify(c)}:{});if(!r.ok)throw Error('请求失败，请检查参数和本地服务');return r.json()}
const init={task:'抗扰持握',shape:'rock',test:'rock',mass:85,size:50,mu:.8,lo:2,hi:6,maxs:4,f:5,s:3,torque:0,paths:12,short:2,control:4,pop:3,gens:2,mutation:.7,cost:.15,seed:42,samples:1,repeat:2,locks:[]}
let list=JSON.parse(localStorage.ml||'null')||[{c:init}],idx=+localStorage.mlIndex||0,b,c,j,page=0
const shapes={rock:'不规则石块',sphere:'球体',box:'长方体',cylinder:'圆柱体'}
const titles=['任务与物体','能力需求分析','拓扑与形态','抓取规划与控制','物理仿真与评测','多目标进化','独立复验与输出']
const fields=[
[['task','操作任务',{'抗扰持握':'抗扰持握','撤托持握':'撤托持握'}],['shape','操作对象',shapes],['mass','质量 · g',5,500],['size','特征尺寸 · mm',20,80],['mu','摩擦系数',.1,2,.05],['hi','设计约束 · 最多指数',2,6]],
[['task','验收目标',{'抗扰持握':'九项扰动全过','撤托持握':'撤托后抓稳'}],['torque','总力矩 · N·m',0,100,.1],['cost','驱动成本权重',0,3,.05]],
[['lo','最少指数',2,6],['hi','最多指数',2,6],['maxs','普通指节数上限',1,4],['f','起始指数量',2,6],['s','普通指活动段',1,4]],
[['tries','尝试上限 · 含首抓',1,32],['control','控制策略',{2:'开环闭合',3:'触觉反馈',4:'触觉反馈 + 制动'}],['paths','候选路径数',1,384],['short','动态预演数',1,384]],
[['seed','随机种子',0,99999],['samples','每手样本数',1,100]],
[['pop','每代手型数',1,20],['gens','迭代代数',1,20],['mutation','邻域变异概率',0,1,.05],['cost','驱动成本权重',0,3,.05]],
[['test','复验物体',shapes],['repeat','每手新样本数',1,100]]]
const scene=new T.Scene(),cam=new T.OrthographicCamera(-100,100,100,-100,.1,1200),root=new T.Group(),renderer=new T.WebGLRenderer({alpha:true,antialias:true})
const el=$('#scene');el.append(renderer.domElement);renderer.setPixelRatio(Math.min(devicePixelRatio,2));scene.add(root,new T.HemisphereLight(0xeef9ff,0x8ca3bf,1.6))
for(let [x,y,z,k] of [[100,200,80,2],[-50,-100,-90,2]]){let l=new T.DirectionalLight(0xffffff,k);l.position.set(x,y,z);scene.add(l)}
cam.position.set(-90,240,128);cam.up.set(1,0,0);cam.lookAt(0,0,0)
let grid=new T.GridHelper(480,32,0x52778b,0x52778b);grid.position.y=-44;grid.material.transparent=true;grid.material.opacity=.23;scene.add(grid)
function draw(){renderer.render(scene,cam)}
function reset(){root.rotation.set(0,-.38,0);cam.zoom=1;cam.updateProjectionMatrix();draw()}
$('#reset').onclick=reset;reset()
new ResizeObserver(()=>{let w=el.clientWidth,h=el.clientHeight,z=100*Math.max(1,h/w);cam.top=z;cam.bottom=-z;cam.left=-z*w/h;cam.right=-cam.left;cam.updateProjectionMatrix();renderer.setSize(w,h,false);draw()}).observe(el)
el.onpointerdown=e=>el.setPointerCapture(e.pointerId)
el.onpointermove=e=>{if(el.hasPointerCapture(e.pointerId)){root.rotateOnWorldAxis(new T.Vector3(1,0,0),e.movementX*.01);root.rotateOnWorldAxis(new T.Vector3(0,0,1),e.movementY*.01);draw()}}
el.onwheel=e=>{e.preventDefault();cam.zoom=Math.max(.5,Math.min(3,cam.zoom*Math.exp(-e.deltaY*.002)));cam.updateProjectionMatrix();draw()}
let serial=0
async function view(h='H'+c.f+c.s,v=false,sample=0,digits=c.digits){
 clearClip()
 let t=++serial,d=await api('geometry',{...c,digits,sample,preview,f:+h[1],s:+h[2],shape:v?c.test:c.shape,seed:c.seed,verify:v})
 if(t!==serial)return
 root.children.forEach(x=>{x.geometry.dispose();x.material.dispose()});root.clear()
 d.parts.forEach(({type,pos,R:r,size:[a,l,z],vertices,faces},i)=>{
 let g
 if(type===7){g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));g.setIndex(faces.flat());g=g.toNonIndexed();g.computeVertexNormals()}
 else g=type===6?new T.BoxGeometry(2*a,2*l,2*z):type===2?new T.SphereGeometry(a): (type===3?new T.CapsuleGeometry(a,l*2,10,24):new T.CylinderGeometry(a,a,l*2,48)).rotateX(Math.PI/2)
 let obj=i===d.parts.length-1
 let m=new T.Mesh(g,new T.MeshStandardMaterial({color:obj?0xee9950:type===6?0x4bbba9:0xd4e2ef,roughness:.51,metalness:.24,side:T.DoubleSide}))
 m.position.set(pos[0]-52,pos[1]-13,pos[2]-10);m.setRotationFromMatrix(new T.Matrix4().set(...r.slice(0,3),0,...r.slice(3,6),0,...r.slice(6),0,0,0,0,1));root.add(m)})
 d.isTest=v;inspector(d,h);$('#type').textContent=h+' · 固定腕';$('#metrics').innerHTML=['手指数量','主动自由度','总力矩 N·m','可选手型'].map((x,i)=>'<label>'+x+'<strong>'+[h[1],d.dof,d.torque.toFixed(2),space()][i]+'</strong></label>').join('');draw()
}
const locked=k=>c.locks.includes(k),space=()=> (locked('f')?1:c.hi-c.lo+1)*(locked('s')?1:c.maxs)
function persist(){localStorage.ml=JSON.stringify(list);localStorage.mlIndex=idx}
function fork(){list.push({c:structuredClone(c),from:idx+1});idx=list.length-1;b=list[idx];c=b.c;j=null;persist()}
function change(k,val){
 let n=structuredClone(c);if(k==='locks')n.locks=val;else n[k]=val
 if(k==='shape'&&!locked('test'))n.test=val
 if(k==='task'&&!locked('control'))n.control=val==='抗扰持握'?4:3
 if(n.paths<6||n.shape!=='rock')n.useCEM=false
 if(n.lo>n.hi)n[k==='lo'?'hi':'lo']=val
 n.f=Math.max(n.lo,Math.min(n.f,n.hi));n.s=Math.min(n.s,n.maxs);n.short=Math.min(n.paths,n.short)
 if(c.locks.some(x=>n[x]!==c[x]))alert('与锁定的参数冲突，请先解锁')
 else{if(b.id)fork();b.c=c=n;persist()}render()
}
function render(){
 if(c.stageGrip&&(!c.useCEM||c.criticVersion!=='v3'||c.short>2||c.optimizeGrip===false))c.stageGrip=false
 c.criticVersion??='v1';c.tries??=4;c.useCritic??=false;c.geometryMatch??=!c.experienceTest;c.avoidFailures??=!c.experienceTest;c.saveFailure??=!c.experienceTest;c.useExperience??=true;c.guardExperience??=true;c.saveSuccess??=true;c.slipObjective??=true
 $('#branches').innerHTML=list.map((x,i)=>'<option '+(i===idx?'selected':'')+'>'+(i?'分支 '+(i+1)+'　← '+x.from:'主实验 · 01')+'</option>').join('')
 $('nav').innerHTML=titles.map((x,i)=>'<button class="'+(page===i?'active':'')+'"><i>0'+(i+1)+'</i>'+x+'</button>').join('')
 document.querySelectorAll('nav button').forEach((x,i)=>x.onclick=()=>{page=i;render()})
 $('#step').textContent='STEP 0'+(page+1)+' / 07';$('h1').textContent=titles[page]
 let notes=['已知物体位姿，从预抓开始。修改已运行的配置会自动创建分支。','重力 '+(c.mass*.00981).toFixed(2)+' N，控制器参考力 2mg/μ ≈ '+(c.mass*.01962/c.mu).toFixed(2)+' N。力矩填 0 沿用模型配置。','包含一根五关节拇指。锁定起始指数量或活动段会固定相应结构基因。','每次失败后重置同一物体，重选接触和夹紧强度。持续试抓跨批次运行，达标或手动停止后保留最佳和最近一批。','最大重叠 ≤ 0.8 mm，滑移 ≤ 10 mm，末段漂移 ≤ 1 mm，末 100 步至少 90 步有接触。','从高分亲代向邻近拓扑变异，兼顾通过率、抓稳率和驱动成本。另跑等量随机对照。','按搜索得分取前三，在新位姿、质心和规划种子上重测。仅全样本通过才推荐。']
 $('#form').innerHTML='<b>'+['实验配置','承载与稳定性','结构搜索空间','路径与反馈','采样与验收','搜索预算','独立测试集'][page]+'</b>'+fields[page].map(([k,name,a,max,step=1])=>'<div class=row><label for="'+k+'">'+name+'</label>'+(max?'<input type=number min='+a+' max='+max+' step='+step+' value='+c[k]:'<select')+' id="'+k+'" '+(locked(k)?'disabled':'')+'>'+(max?'':Object.entries(a).map(([v,l])=>'<option value="'+v+'" '+(v==c[k]?'selected':'')+'>'+l+'</option>').join('')+'</select>')+'<button class="lock '+(locked(k)?'locked':'')+'" data-key="'+k+'">'+(locked(k)?'解锁':'锁定')+'</button></div>').join('')+'<p>'+notes[page]+'</p><button class=next>'+(page<6?'下一步　→':'运行完整实验')+'</button>'
 for(let [k] of fields[page])$('#'+k).onchange=e=>{let x=e.target;if(!x.value||!x.checkValidity()){x.reportValidity();x.value=c[k];return}change(k,typeof c[k]==='number'?+x.value:x.value)}
 document.querySelectorAll('.lock').forEach(x=>x.onclick=()=>{let k=x.dataset.key;change('locks',locked(k)?c.locks.filter(y=>y!==k):[...c.locks,k])})
 $('.next').onclick=()=>{if(page<6){page++;render()}else $('#run').click()}
 preview={};tools();editDigits();view();report()
}
function popup(html){$('#modalBody').innerHTML=html;$('dialog').showModal()}
const table=(heads,rows)=>'<table><tr>'+heads.split(' ').map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'
function report(){
 let active=j&&['暂停','计算中','排队'].includes(j.status)
 $('#run').disabled=!!active;$('#run').textContent=active?j.status:b.id?'＋　分支重跑':'▶　自动运行'
 let box=$('#details'),n=Math.min(c.jointSearch&&!locked('digits')?100:space(),c.pop*c.gens)
 if(!j){box.innerHTML='<b>运行计划</b><p>拓扑搜索　'+n+' 款　　 / 　　随机对照　'+n+' 款　　 / 　　独立复验　'+Math.min(3,n)+' 款　　 · 　　共 '+(2*n*c.samples+Math.min(3,n)*c.repeat)+' 个样本，每样本最多 '+c.tries+' 次尝试</p>结构锁定　'+(locked('f')?c.f+' 指':'指数量可变')+'　·　'+(locked('s')?c.s+' 节':'活动段可变');return}
 let rows=j.rows,win=rows.filter(r=>r.stage==='复验'&&r.passN===r.n&&!rows.some(z=>(r.source==null?z.hand===r.hand:z.uid===r.source)&&z.stage==='搜索'&&z.invalid)).sort((a,b)=>b.score-a.score)[0]
 let search=rows.filter(r=>r.stage==='搜索')
 box.innerHTML='<div class=bar><b>'+j.status+'　'+rows.length+' / '+(j.total||'…')+'</b><span></span>'+(active&&j.status!=='排队'?'<button id=pause>'+(j.status==='暂停'?'继续':'暂停')+'</button><button id=stop>停止</button>':'')+'</div><progress value="'+rows.length+'" max="'+(j.total||1)+'"></progress><p>'+(rows[0]?.stage.startsWith('抓法')?'主动采集 · 固定 H54 与同一石块，每个抓法独立执行。得分为通过扰动项的比例。':j.config.experienceTest&&rows[0]?.stage==='测试'?'H54 · '+(j.config.useCritic?'Grasp Critic '+(j.config.criticVersion||'v1')+(j.config.useCEM?((j.config.optimizeGrip??(j.config.criticVersion==='v3'))?(j.config.stageGrip?(j.config.adaptiveGrip?' + CEM（自适应）':' + CEM（分阶段）'):' + CEM（含力度）'):' + CEM（姿态）'):''):j.config.avoidFailures?'成功 + 失败 + 几何':j.config.useExperience?'成功经验 v86':'无经验库')+' · '+rows.length+' 个配对石块':j.status==='完成'?win?'复验通过 · 推荐 '+win.hand+'　<a download="'+win.hand+'.xml" href="/asset/'+j.id+'/'+win.hand+(win.uid==null?'':'-'+win.uid)+'">下载手型 XML ↓</a>':'没有手型通过全部复验样本':j.status==='错误'?'运行异常，请查看日志':'按手型更新进度')+'　 · 　◆ 通过率与自由度的非支配解</p>'+table('阶段 手型 自由度 抓稳 任务通过 得分 样本',rows.map((r,i)=>[r.stage+(r.stage==='测试'?r.sampleIndex+1:r.g||''),'<button data-h='+i+'>'+r.hand+'</button>'+(search.includes(r)&&!r.invalid&&!search.some(a=>!a.invalid&&a.dof<=r.dof&&a.passN>=r.passN&&(a.dof<r.dof||a.passN>r.passN))?' ◆':''),r.dof,r.stable+'/'+r.n,r.passN+'/'+r.n,r.score,'<button data-i='+i+'>详情</button>']))
 if(rows[0]?.stage==='测试'){
 let data=rows.map(r=>r.rows[0]);$('#details table').insertAdjacentHTML('beforebegin','<p>首抓抓稳 '+data.filter(s=>s.attempts[0]?.stable).length+' / '+data.length+'　有效初态平均尝试 '+(data.reduce((n,s)=>n+s.attempts.length,0)/Math.max(1,data.filter(s=>s.attempts.length).length)).toFixed(2)+' 次　九项全过 '+data.filter(s=>s.all9).length+' / '+data.length+'</p>')
 }
 let measured=search.flatMap(r=>r.rows)
 if(measured.some(a=>a.attempts)){
 let first=measured.filter(a=>a.attempts?.[0]?.stable).length,final=measured.filter(a=>a.stable).length
 $('#details table').insertAdjacentHTML('beforebegin','<p>搜索样本 '+measured.length+'　首抓抓稳 '+first+'　重试后抓稳 '+final+'　新增恢复 '+(final-first)+'　共 '+measured.reduce((n,a)=>n+a.attempts.length,0)+' 次试抓</p>')
 }
 graph(search,rows)
 document.querySelectorAll('[data-h]').forEach(x=>x.onclick=()=>{let r=rows[x.dataset.h];preview={};view(r.hand,r.stage==='复验',r.sampleIndex??0,r.digits);$('#view').scrollIntoView({block:'center'})})
 document.querySelectorAll('[data-i]').forEach(x=>x.onclick=()=>{let r=rows[x.dataset.i];popup('<h3>'+r.hand+' · '+r.stage+'</h3>'+(r.digits?'<details><summary>查看候选参数</summary>'+table('手指 长度% 半径% X/mm Y/mm Z/mm',Object.entries(r.digits).filter(([k])=>k==='thumb'||+k[1]<+r.hand[1]-1).map(([k,v])=>[k==='thumb'?'拇指':'普通指 '+(+k[1]+1),...v]))+'</details>':'')+r.rows.map((a,i)=>a.attempts?'<details><summary>样本 '+((r.sampleIndex??i)+1)+' · '+(a.invalid?'初始碰撞':('最佳第 '+a.attempt+' 次 / 共 '+a.attempts.length+' 次'))+'</summary>'+(a.initial?.length?'<p>初态 '+a.initial.map(q=>q.join(' ')).join('，')+(a.invalid?' · 未消除':' · 已调姿避让')+'</p>':'')+a.attempts.map((t,k)=>'<button data-replay='+i+' data-attempt='+k+'>▶ '+textAttempt(t)+'</button>').join('')+'</details>':a.trace?'<button data-replay='+i+'>▶ 回放样本 '+(i+1)+'</button>':'').join('')+table('样本 重叠/mm 滑移/mm 漂移/mm 扰动掩码 诊断',r.rows.map((a,i)=>a.error?[i+1,'仿真错误']: [i+1,...[a.depth,a.slip,a.drift].map(v=>v.toFixed(3)),a.stable?a.mask:'未执行',a.invalid?'初始碰撞':a.depth>.8?'重叠超限':a.slip>10?'滑落':a.drift>1?'漂移':!a.stable?'接触不足':a.all9?'九项通过':'已抓稳'])));document.querySelectorAll('[data-replay]').forEach(btn=>btn.onclick=()=>replay(r,+btn.dataset.replay,btn.dataset.attempt))})
 if($('#pause'))for(let id of ['pause','stop'])$('#'+id).onclick=async()=>{await api('control',{id:b.id,op:id==='stop'?'停止':j.status==='暂停'?'计算中':'暂停'});poll()}
}
let timer
async function poll(){clearTimeout(timer);let id=b.id;if(!id)return
 let data=await api('job/'+id);if(id!==b.id)return;j=data;report();if(['排队','计算中','暂停'].includes(j.status))timer=setTimeout(poll,650)}
$('#run').onclick=async()=>{if(b.id)fork();let current=b;$('#run').disabled=true;let result=await api('run',c);current.id=result.id;persist();if(b===current){render();poll();$('#details').scrollIntoView({block:'nearest'})}}
$('#fork').onclick=()=>{fork();render()}
function select(i){idx=i;b=list[i];c=b.c;j=null;persist();render();poll()}
$('#branches').onchange=e=>select(e.target.selectedIndex)
const examples=window.labExamples||[]
$('#historyBtn').onclick=async()=>{popup('<h3>本地实测 · 打开结果</h3>'+examples.map((id,i)=>'<button data-demo='+i+'>'+['C · v2','D · v3','E · 分阶段','F · 自适应'][i]+'</button>').join(' ')+'<h3>P4.2D · 远端历史基准</h3><p>原始实验汇总，独立于本次搜索。</p>'+table('方法 样本 抓稳 九项全过 通过率',(await api('history')).map(r=>[r.method,r.N,r.hold,r.pass9,(100*r.pass9/r.N).toFixed(1)+'%'])))
$('#save').onclick=()=>{let a=document.createElement('a');a.download='MorphLab-'+(idx+1)+'.json';a.href=URL.createObjectURL(new Blob([JSON.stringify({branch:idx+1,...b,result:j},null,2)]));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
window.onunhandledrejection=e=>{$('#run').disabled=false;$('#details').textContent=e.reason.message}
document.querySelectorAll('[data-demo]').forEach(x=>x.onclick=async()=>{let id=examples[x.dataset.demo],r=await api('job/'+id);let i=list.findIndex(z=>z.id===id);if(i<0)i=list.push({id,c:r.config,from:'实测'})-1;$('dialog').close();page=6;select(i);$('#details').scrollIntoView()})
}
let preview={},shown,geom
function update(patch){
 if(Object.keys(patch).some(k=>locked(k)))return
 if(b.id)fork()
 Object.assign(c,patch);persist();render()
}
function analysis(){
 let strict=c.task==='抗扰持握',complex=c.shape==='rock'||c.shape==='box',load=c.mass*.00981,ref=2*load/c.mu
 let desired={control:strict||ref>3?4:3,paths:complex?48:24,short:complex?6:3,f:Math.max(c.lo,Math.min(c.hi,complex||strict?5:3)),s:Math.min(c.maxs,3)}
 for(let k in desired)if(locked(k))delete desired[k]
 if(desired.short)desired.short=Math.min(desired.short,desired.paths||c.paths)
 if(desired.paths)desired.paths=Math.max(desired.paths,desired.short||c.short)
 return {desired,html:'<b>任务分解 · '+shapes[c.shape]+'</b><p>01　'+(complex?'棱角与不规则表面，增加接触候选':'曲面容易滚动，优先形成对向接触')+'<br>02　抵抗 '+load.toFixed(2)+' N 重力，参考夹紧力 '+ref.toFixed(2)+' N<br>03　撤托后检查滑移、漂移和接触连续性'+(strict?'<br>04　从抓稳状态分别执行九项扰动':'')+'</p><p>规则建议　H'+(desired.f||c.f)+(desired.s||c.s)+' · '+(desired.paths||c.paths)+' 条路径 · 预演 '+(desired.short||c.short)+' 条 · '+fields[3][0][2][desired.control||c.control]+'</p><button id=apply>应用建议，保留锁定项</button>'}
}
function tools(){
 $('#extras')?.remove()
 $('#form').insertAdjacentHTML('afterbegin','<div id=extras></div>')
 let x=$('#extras')
 if(page===0){
 x.innerHTML='<details '+(c.pose?'open':'')+'><summary>物体位姿　·　'+(c.pose?'手动':'自动采样')+'</summary><p>固定腕世界坐标，位置 mm，外旋 XYZ °。复验默认重新采样。</p><div id=posefields></div><div class=row><button id=manual>固定当前位姿</button><button id=auto>自动采样</button><button id=pin class=lock>'+(locked('pose')?'解锁':'锁定位姿')+'</button></div><label><input type=checkbox id=same '+(c.pinTest?'checked':'')+'> 复验沿用设定位姿</label></details>'
 $('#manual').onclick=()=>update({pose:geom.pose.map(a=>+a.toFixed(4))})
 $('#auto').onclick=()=>update({pose:null,pinTest:false})
 $('#pin').onclick=()=>change('locks',locked('pose')?c.locks.filter(x=>x!=='pose'):[...c.locks,'pose'])
 $('#same').onchange=e=>update({pinTest:e.target.checked})
 for(let id of ['manual','auto','same'])$('#'+id).disabled=locked('pose')||(!c.pose&&id!=='manual')
 $('#manual').disabled=true
 $('#pin').disabled=!c.pose&&!locked('pose')
 }
 if(page===3){
 x.innerHTML='<div id=criticPanel><label><input type=checkbox id=useCritic '+(c.useCritic?'checked':'')+'> Grasp Critic · 神经网络辅助选抓</label><select style="width:100%" id=criticVersion><option value=v1>v1 · 历史数据</option><option value=v2>v2 · H54 万条主动采集</option><option value=v3>v3 · 九项抗扰、滑移、穿透</option></select><label><input type=checkbox id=useCEM '+(c.useCEM?'checked':'')+'> CEM · 迭代生成抓法</label><label><input type=checkbox id=gripSearch '+((c.optimizeGrip??(c.criticVersion==='v3'))?'checked ':'')+(c.useCEM?'':'disabled')+'> 搜索夹紧力度</label><label><input type=checkbox id=stageGrip '+(c.stageGrip?'checked ':'')+(c.useCEM&&c.criticVersion==='v3'&&(c.optimizeGrip??true)&&c.short<=2?'':'disabled')+'> 分阶段 · v3 先选姿态，再固定姿态调力度</label><label><input type=checkbox id=adaptiveGrip '+(c.adaptiveGrip&&c.stageGrip?'checked ':'')+(c.stageGrip?'':'disabled')+'> 失败后自适应调压或换姿态</label><small>仅石块，至少 6 条路径。三轮共用候选预算。分阶段最多预演两档力度。</small><p id=criticInfo></p></div><b>成功与失败经验库</b><p id=libStats>读取本地库…</p>'
 $('#adaptiveGrip').onchange=e=>update({adaptiveGrip:e.target.checked})
 $('#stageGrip').onchange=e=>update({stageGrip:e.target.checked,independentGripRng:true})
 $('#gripSearch').onchange=e=>update({stageGrip:false,optimizeGrip:e.target.checked,independentGripRng:true})
 $('#useCEM').disabled=c.shape!=='rock'||c.paths<6
 $('#useCEM').onchange=e=>update(e.target.checked?{useCEM:true,useCritic:true,criticVersion:c.criticVersion==='v3'?'v3':'v2'}:{useCEM:false})
 $('#useCritic').onchange=e=>update({useCritic:e.target.checked,useCEM:!!c.useCEM&&e.target.checked})
 $('#criticVersion').value=c.criticVersion;$('#criticVersion').onchange=e=>update({criticVersion:e.target.value,useCEM:!!c.useCEM&&e.target.value!=='v1'})
 api(c.criticVersion==='v3'?'critic-v3':c.criticVersion==='v2'?'critic-v2':'critic').then(a=>{let el=x.querySelector('#criticInfo');if(el)el.textContent=(c.shape==='rock'?'预计抓稳及九项全过概率，先评分再物理预演。':'仅石块启用，其他物体沿用原规则。')+'训练 '+a.train.n+' 次 · '+a.train.hands.length+' 种手型。H54 留出集 AUC '+a.metrics.hold.auc.toFixed(2)+' / '+a.metrics.strict.auc.toFixed(2)+'，概率仅供选抓参考。'})
 api('experience').then(a=>{let status=x.querySelector('#libStats');if(status)status.textContent=a.failures+' 条失败记录 · '+a.size+' 条抓稳经验 · '+a.strict+' 条抗扰全过。石块按 64 个方向比较外形。相似失败抓法降权，抗扰失败仅影响抗扰任务。'})
 for(let [k,name] of [['useExperience','优先复用相似抓法'],['guardExperience','与常规抓法预演择优（至少两条预演）'],['geometryMatch','匹配石块几何形状'],['avoidFailures','避开相似失败动作'],['saveSuccess','保存新成功动作'],['saveFailure','保存新失败动作']]){
 let l=document.createElement('label');l.style.display='block';l.innerHTML='<input type=checkbox id="'+k+'" '+(c[k]?'checked':'')+'> '+name;x.append(l);l.firstChild.onchange=e=>update({[k]:e.target.checked})}
 }
 if(page===5){
 for(let [k,name] of [['jointSearch','联合变异长度、半径与安装点'],['slipObjective','优先抓稳、低滑移与持续承载，全部抓稳后计成本'],['paired','固定拓扑顺序用于配对对照']]){
 let l=document.createElement('label');l.style.display='block';l.innerHTML='<input type=checkbox id="'+k+'" '+(c[k]?'checked':'')+'> '+name;x.append(l);l.firstChild.onchange=e=>update({[k]:e.target.checked})}
 x.insertAdjacentHTML('beforeend','<p>变异概率逐参数生效。联合搜索最多 100 个候选。固定拓扑顺序时仅尺寸继承精英亲代。</p>')
 }
 if(page===1){let a=analysis();x.innerHTML=a.html;$('#apply').onclick=()=>update(a.desired)}
 if(page===2){
 x.innerHTML='<b>选择拓扑 · 指数 × 活动段</b><div id=matrix></div><details><summary>逐关节姿态预览</summary><p>仅用于检查活动方向，不改变仿真起点。</p><button id=clear>恢复预抓</button><div id=joints></div></details>'
 for(let f=2;f<=6;f++)for(let s=1;s<=4;s++){
 let btn=document.createElement('button');btn.textContent='H'+f+s;btn.disabled=f<c.lo||f>c.hi||s>c.maxs||locked('f')&&f!==c.f||locked('s')&&s!==c.s
 if(f===c.f&&s===c.s)btn.className='active'
 btn.onclick=()=>update({...locked('f')?{}:{f},...locked('s')?{}:{s}})
 $('#matrix').append(btn)}
 $('#clear').onclick=()=>{preview={};$('#joints').innerHTML='';view()}
 }
}
function inspector(d,h){
 geom=d
 if(!$('#gap'))$('#metrics').insertAdjacentHTML('beforebegin','<div id=gap></div>')
 $('#gap').textContent=(Object.keys(preview).length?'关节预览':'初始姿态')+'　·　手物间距 '+d.gap.toFixed(2)+' mm'+(d.gap<0?'　初始重叠，请移开物体':'')
 $('#gap').style.color=d.gap<0?'#ff9671':'#8fbdc7'
 if(page===0&&h==='H'+c.f+c.s&&!d.isTest){
 $('#manual').disabled=locked('pose')||!!c.pose
 $('#posefields').innerHTML=(c.pose||d.pose).map((v,i)=>'<label>'+['X','Y','Z','Rx','Ry','Rz'][i]+'<input type=number step=any min=-360 max=360 value="'+(+v.toFixed(4))+'" '+(locked('pose')?'disabled':'')+'></label>').join('')
 document.querySelectorAll('#posefields input').forEach((el,i)=>el.onchange=()=>{if(!el.value||!el.reportValidity())return;let pose=[...(c.pose||d.pose)];pose[i]=+el.value;update({pose})})
 }
 if(page===2&&shown!==h)$('#joints').innerHTML=''
 shown=h
 if(page===2&&!$('#joints').children.length){
 for(let [name,min,max,v] of d.joints){
 let label=document.createElement('label')
 label.innerHTML=name+' <output>'+v.toFixed(1)+'°</output><input type=range step=0.1 min="'+min+'" max="'+max+'" value="'+v+'">'
 label.querySelector('input').oninput=e=>{preview[name]=+e.target.value;label.querySelector('output').textContent=(+e.target.value).toFixed(1)+'°';view(h)}
 $('#joints').append(label)}
 }
}
function graph(search,rows){
 if(!search.length)return
 let gens=[...new Set(search.map(r=>r.g))]
 let html='<b>进化过程</b><p>每代平均任务通过率　<span style="color:#65e3c3">■ 搜索</span>　<span style="color:#eaac64">■ 等量随机</span>　·　点击手型查看三维模型</p>'
 const rate=rs=>rs.length?100*rs.reduce((s,r)=>s+r.passN,0)/rs.reduce((s,r)=>s+r.n,0):null
 if(gens.length>1){
  let scores=gens.map(g=>Math.max(...search.filter(r=>r.g===g).map(r=>r.score)))
  let lo=Math.min(...scores),hi=Math.max(...scores)
  html+='<p>当代最佳得分　'+scores.join('　→　')+'</p><svg width="100%" height="72" viewBox="0 0 600 72" preserveAspectRatio="none"><polyline fill="none" stroke="#65e3c3" stroke-width="2" points="'+scores.map((s,i)=>[5+590*i/(scores.length-1),hi===lo?36:63-54*(s-lo)/(hi-lo)].join(',')).join(' ')+'"/></svg>'
 }
 for(let g of gens){
 let group=search.filter(r=>r.g===g),start=search.indexOf(group[0]),base=rows.filter(r=>r.stage==='随机').slice(start,start+group.length)
 html+='<div class=gen><em>G'+g+'</em><div>'+[rate(group),rate(base)].map((v,i)=>'<div class=row><div class=track><div style="background:'+(i?'#eaac64':'#65e3c3')+';width:'+(v||0)+'%"></div></div>'+(v===null?'待测':v.toFixed(1)+'%')+'</div>').join('')+'</div><div>'+group.map(r=>'<button data-g="'+search.indexOf(r)+'">'+(r.parent?r.parent+' → ':'')+r.hand+' · '+r.score+'</button>').join(' ')+'</div></div>'
 }
 $('#details table').insertAdjacentHTML('beforebegin',html+'<p>按钮显示亲代、候选及综合得分。初始碰撞按无效样本计入分母并扣分。</p>')
 document.querySelectorAll('[data-g]').forEach(x=>x.onclick=()=>{preview={};view(search[x.dataset.g].hand,false,0,search[x.dataset.g].digits);$('#view').scrollIntoView({block:'center'})})
}

let digit='d0',drag=null,clip=[],playing=false,raf=0,streaming=false,stream,playhead=0,lastTime,originPose
const ray=new T.Raycaster(),plane=new T.Plane()
function pointer(e){
 let r=el.getBoundingClientRect()
 ray.setFromCamera(new T.Vector2((e.clientX-r.left)*2/r.width-1,1-(e.clientY-r.top)*2/r.height),cam)
}
el.onpointerdown=e=>{
 el.setPointerCapture(e.pointerId)
 if(!geom||locked('pose')||clip.length||streaming||shown!=='H'+c.f+c.s||geom.isTest)return
 pointer(e)
 let mesh=root.children.at(-1)
 if(!ray.intersectObject(mesh).length)return
 plane.setFromNormalAndCoplanarPoint(cam.getWorldDirection(new T.Vector3()),mesh.getWorldPosition(new T.Vector3()))
 drag={mesh,start:mesh.position.clone(),point:ray.ray.intersectPlane(plane,new T.Vector3()),x:e.clientX,y:e.clientY}
}
const orbit=el.onpointermove
el.onpointermove=e=>{
 if(!drag)return orbit(e)
 pointer(e)
 let delta=ray.ray.intersectPlane(plane,new T.Vector3()).sub(drag.point).applyQuaternion(root.quaternion.clone().invert())
 drag.mesh.position.copy(drag.start).add(delta);draw()
 $('#gap').textContent='物体中心 mm　'+geom.pose.slice(0,3).map((a,i)=>(a+delta.getComponent(i)).toFixed(2)).join('　')
}
el.onpointerup=e=>{
 if(!drag)return
 el.onpointermove(e)
 let delta=drag.mesh.position.clone().sub(drag.start);drag=null
 if(delta.length()<.05||delta.length()>250){view();return}
 update({pose:geom.pose.map((a,i)=>i<3?a+delta.getComponent(i):a)})
}
el.onpointercancel=()=>{drag=null;view()}
function editDigits(){
 if(page!==2)return
 if(digit!=='thumb'&&+digit[1]>=c.f-1)digit='d0'
 let group=document.createElement('div');group.id='digits'
 $('#matrix').after(group)
 let values=c.digits?.[digit]||[100,100,0,0,0]
 group.innerHTML='<div class=row><b>指形与安装点</b><select id=finger>'+[...Array.from({length:c.f-1},(_,i)=>'d'+i),'thumb'].map(k=>'<option value="'+k+'" '+(k===digit?'selected':'')+'>'+(k==='thumb'?'拇指':'普通指 '+(+k[1]+1))+'</option>').join('')+'</select></div>'+['指长 %','半径 %','根部 X 偏移 mm','根部 Y 偏移 mm','根部 Z 偏移 mm'].map((name,i)=>'<div class=row><label>'+name+'</label><input data-d="'+i+'" type=number min="'+(i<2?70:-10)+'" max="'+(i<2?130:10)+'" step="0.1" value="'+values[i]+'" '+(locked('digits')||locked(digit+'.'+i)?'disabled':'')+'><button data-lockgene='+i+' class=lock>'+(locked(digit+'.'+i)?'解锁':'锁定')+'</button></div>').join('')+'<div class=row><button id=restore>恢复本指</button><button id=freeze>'+(locked('digits')?'解锁':'锁定')+'全部指形</button></div><p>从拇指侧起编号。拇指沿指骨轴缩放。阶段 06 开启联合变异，锁定项保持原值。</p>'
 $('#finger').onchange=e=>{digit=e.target.value;group.remove();editDigits()}
 group.querySelectorAll('input').forEach(input=>input.onchange=()=>{
 if(!input.value||!input.reportValidity())return
 let v=[...values];v[input.dataset.d]=+input.value;update({digits:{...c.digits,[digit]:v}})
 })
 group.querySelectorAll('[data-lockgene]').forEach(btn=>btn.onclick=()=>{let k=digit+'.'+btn.dataset.lockgene;change('locks',locked(k)?c.locks.filter(x=>x!==k):[...c.locks,k])})
 $('#restore').disabled=locked('digits')||c.locks.some(k=>k.startsWith(digit+'.'))
 $('#restore').onclick=()=>{let d={...c.digits};delete d[digit];update({digits:d})}
 $('#freeze').onclick=()=>change('locks',locked('digits')?c.locks.filter(k=>k!=='digits'):[...c.locks,'digits'])
}
$('#metrics').insertAdjacentHTML('beforebegin','<div id=player><div class=row><button id=live>▶ 实时试抓</button><button id=repeatLive>持续试抓</button><button id=play disabled>播放</button><input id=scrub type=range min=0 max=0 value=0><select id=speed><option value="1">1×</option><option value=".25">¼×</option><option value=".5">½×</option></select><button id=exit>复位</button></div><select id=tryList hidden style="width:100%;margin-top:8px;font-size:12px"></select><p id=readout>拖动物体改变位置，拖动空白旋转视角</p></div>')
function pauseClip(){playing=false;cancelAnimationFrame(raf);$('#play').textContent='播放'}
function clearClip(){
 loop=false;liveBank=[];bestLive=null;stopLive();showLive()
 pauseClip();stream?.abort();streaming=false;clip=[];playhead=0;$('#scrub').value=0;$('#scrub').max=0;$('#play').disabled=true;$('#live').disabled=false
 showBranches(null);$('#readout').textContent='拖动物体改变位置，拖动空白旋转视角'
}
function paint(i){
 let [ms,f,parts]=clip[i]
 parts.forEach(([x,y,z,...r],k)=>{
 let m=root.children[k];m.position.set(x-52,y-13,z-10)
 m.setRotationFromMatrix(new T.Matrix4().set(...r.slice(0,3),0,...r.slice(3,6),0,...r.slice(6),0,0,0,0,1))
 })
 $('#scrub').value=i;$('#gap').textContent=(ms<600?'闭合':ms<700?'夹紧':'撤托')+'　'+ms+' ms　·　物体法向力总和 '+f.toFixed(2)+' N';draw()
}
function tick(now){
 if(!playing)return
 playhead=Math.min(clip.at(-1)[0],playhead+Math.max(0,now-lastTime)*+$('#speed').value);lastTime=now
 paint(Math.min(clip.length-1,Math.floor(playhead/10)))
 if(!streaming&&playhead>=clip.at(-1)[0])return pauseClip()
 raf=requestAnimationFrame(tick)
}
function playClip(){
 if(!clip.length)return
 if(playhead>=clip.at(-1)[0])playhead=0
 playing=true;lastTime=performance.now();$('#play').textContent='暂停';raf=requestAnimationFrame(tick)
}
$('#play').onclick=()=>playing?pauseClip():playClip()
$('#scrub').oninput=e=>{if(!clip.length)return;pauseClip();playhead=clip[e.target.value][0];paint(+e.target.value)}
$('#exit').onclick=()=>{preview={};render()}
function ready(){ $('#scrub').max=clip.length-1;$('#play').disabled=false }
async function replay(r,i,idx){
 $('dialog').close();preview={}
 let p=view(r.hand,r.stage==='复验',r.sampleIndex??i,r.digits),token=serial
 await p;if(token!==serial)return
 let attempt=idx===undefined?r.rows[i]:r.rows[i].attempts[idx];let frames=await api('trace/'+attempt.trace);if(token!==serial)return
 clip=frames;ready();showBranches(attempt);$('#readout').textContent=r.hand+' · '+r.stage+' · 样本 '+((r.sampleIndex??i)+1)+'　'+(attempt.action?textAttempt(attempt):'实测轨迹')
 $('#view').scrollIntoView({block:'center'});playClip()
}
let loop=false,liveBank=[],bestLive=null
function showBranches(x){
 let e=document.querySelector('#branchReadout')
 if(!e){e=document.createElement('div');e.id='branchReadout';e.style.cssText='font-size:12px;line-height:1.7;padding:5px';$('#readout').after(e)}
 e.textContent=x?.critic?.branches?'抓稳后通过概率 / 实测　'+['持续','加重50%','加重100%','+X','−X','+Y','−Y','+扭','−扭'].map((v,i)=>v+' '+Math.round(x.critic.branches[i]*100)+'%'+(x.stable?(x.mask[i]==='1'?'✓':'×'):'—')).join('　'):''
}
function textAttempt(x){
 return (x.critic?.branches?'预测滑移 '+x.critic.slipMM.toFixed(1)+' mm · 穿透风险 '+Math.round(100*x.critic.penetration)+'% · ':'')+(x.cemRounds?.length?(x.cemRounds.at(-1).stage==='grip'?'固定姿态调力度 · ':'CEM ')+x.cemRounds.map(r=>r.count).join('+')+(x.cemSelected?' 迭代候选 · ':' 初始候选 · '):'')+(x.critic?'预测抓稳 '+Math.round(x.critic.hold*100)+'% / 抗扰 '+Math.round(x.critic.strict*100)+'%　实测 ':'')+'#'+x.attempt+' '+x.action+' ×'+x.gain.toFixed(2)+' · '+x.reason+' · 滑移 '+x.slip.toFixed(2)+' mm · 重叠 '+x.depth.toFixed(2)+' mm · 抗扰 '+[...x.mask].filter(v=>v==='1').length+'/9'+(x.reordered?' · 已重排候选':'')+(x.failureMatch?' · 近似失败 '+(x.failureMatch<0?'本轮第 '+(-x.failureMatch)+' 次':'#'+x.failureMatch):'')
}
function chooseLive(n){
 let rec=liveBank[n];if(!rec)return
 pauseClip();clip=rec.frames;playhead=0;ready();showBranches(rec.x);$('#readout').textContent=textAttempt(rec.x);paint(0);playClip()
}
function showLive(){
 $('#tryList').innerHTML=liveBank.map(({x},i)=>'<option value="'+i+'">'+textAttempt(x)+'</option>').join('')
 $('#tryList').hidden=!liveBank.length
 $('#tryList').value=liveBank.indexOf(bestLive)
}
function stopLive(){
 loop=false;stream?.abort();streaming=false;$('#live').disabled=false;$('#repeatLive').textContent='持续试抓';$('#tryList').disabled=false
}
$('#tryList').onchange=e=>chooseLive(+e.target.value)
$('#repeatLive').onclick=()=>{if(streaming){stopLive();return}startLive(true)}
$('#live').onclick=()=>startLive(false)
async function startLive(repeat){
 preview={};let p=view(),token=serial;await p;if(token!==serial)return
 loop=repeat;streaming=true;stream=new AbortController();$('#live').disabled=true;$('#repeatLive').textContent='停止';$('#readout').textContent='正在规划并仿真…'
 let offset=0
 try{
 do{
 let res=await fetch('/live',{method:'POST',body:JSON.stringify({...c,offset}),signal:stream.signal})
 if(!res.ok)throw Error()
 let reader=res.body.pipeThrough(new TextDecoderStream()).getReader(),buf='',batch=[],result
 while(true){
 let {value,done}=await reader.read();if(token!==serial||!streaming)return
 if(done)break
 buf+=value;let lines=buf.split('\n');buf=lines.pop()
 for(let line of lines){
 let a=JSON.parse(line)
 if(a.begin){showBranches(null);pauseClip();clip=[];batch.push(clip);playhead=0;$('#readout').textContent='第 '+a.begin+' 次试抓 · 重置至相同初态';$('#tryList').disabled=true}
 else if(Array.isArray(a)){clip.push(a);ready();if(clip.length===1)playClip()}
 else result=a
 }
 }
 if(!result||result.error!==undefined)throw Error()
 if(result.invalid){$('#readout').textContent='初始碰撞 · '+result.remaining.map(x=>x.join(' ')).join('，');break}
 let rank=x=>x.all9*10000+x.stable*5000+x.mask.split('1').length*200+(x.depth<=.8?1500:0)+x.stop-x.drift*.01-x.slip*.001
 liveBank=result.attempts.map((x,i)=>({x,frames:batch[i]}))
 if(bestLive)liveBank.unshift(bestLive)
 bestLive=liveBank.reduce((a,b)=>rank(a.x)>=rank(b.x)?a:b)
 showLive();offset+=batch.length
 if(!loop||result.all9||(c.task==='撤托持握'&&result.stable))break
 }while(token===serial&&streaming)
 }catch(e){if(token===serial&&e.name!=='AbortError')$('#readout').textContent='试抓中断，请检查服务'}
 finally{if(token===serial){stopLive();if(bestLive)chooseLive(liveBank.indexOf(bestLive))}}
}

select(idx)
