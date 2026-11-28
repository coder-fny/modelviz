/* Build the list on first open. Large traces can contain thousands of operators. */
function mountCoverage(build, openItem, scope){
  const box=document.createElement('details');
  box.id='coverage';box.className='parameter-card coverage';
  const summary=document.createElement('summary');summary.textContent='覆盖清单';
  box.append(summary);document.getElementById('modelParameters').after(box);
  box.addEventListener('toggle',()=>{
    if(!box.open||box.children.length>1)return;
    const rows=build(),counts=new Map();
    for(const r of rows)counts.set(r.group,(counts.get(r.group)||0)+1);
    const note=document.createElement('p');note.textContent=scope;box.append(note);
    const tools=document.createElement('div');tools.className='coverage-tools';
    const select=document.createElement('select'),search=document.createElement('input');
    select.setAttribute('aria-label','覆盖范围');
    for(const [group,count] of counts)select.add(new Option(group+'（'+count+'）',group));
    search.type='search';search.placeholder='搜索层号、分支或路径';search.setAttribute('aria-label',search.placeholder);
    tools.append(select,search);box.append(tools);
    const list=document.createElement('div'),pager=document.createElement('div');
    list.className='coverage-list';pager.className='coverage-tools';
    const prev=document.createElement('button'),next=document.createElement('button'),status=document.createElement('span');
    prev.textContent='上一页';next.textContent='下一页';status.setAttribute('aria-live','polite');
    pager.append(prev,status,next);box.append(list,pager);
    let page=0;
    function draw(){
      const q=search.value.trim().toLowerCase();
      const hits=rows.filter(r=>r.group===select.value&&(r.label+' '+r.evidence).toLowerCase().includes(q));
      list.replaceChildren();
      for(const r of hits.slice(page*10,page*10+10)){
        const button=document.createElement('button'),label=document.createElement('span'),badge=document.createElement('small');
        label.textContent=r.label;badge.textContent=r.evidence;button.append(label,badge);
        button.onclick=()=>openItem(r.target,button);list.append(button)
      }
      prev.disabled=page===0;next.disabled=(page+1)*10>=hits.length;
      status.textContent=hits.length?(page*10+1)+'–'+Math.min((page+1)*10,hits.length)+' / '+hits.length:'没有匹配项'
    }
    select.onchange=search.oninput=()=>{page=0;draw()};prev.onclick=()=>{page--;draw()};next.onclick=()=>{page++;draw()};draw()
  });
}
