#!/usr/bin/env node
// Bakes a crawlable static listing + ItemList JSON-LD into opportunities.html
// from data/opportunities.json. The client script re-renders on load (progressive
// enhancement); this makes the board visible to search engines and no-JS visitors.
// Run: node scripts/build-opportunities.mjs   (no dependencies)
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const SITE = 'https://modelanalysishub.com';
const LABEL = { scholarship:'Scholarship', fellowship:'Fellowship', internship:'Internship', job:'Job', competition:'Competition', grant:'Grant', training:'Training' };

const today = new Date(); today.setHours(0,0,0,0);
const days = d => Math.round((new Date(d+'T00:00:00') - today) / 864e5);
const fmt  = d => new Date(d+'T00:00:00').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric'});
const esc  = s => String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const isNew = o => { if(!o.added) return false; const n=days(o.added); return n<=0 && n>=-21; };

function badge(o){
  if(!o.deadline) return '<span class="due">Date to confirm</span>';
  const n = days(o.deadline);
  const t = n===0?'Closes today':n===1?'Closes tomorrow':'Closes '+fmt(o.deadline)+' · '+n+' days';
  return '<span class="due'+(n<=14?' soon':'')+'">'+t+(o.verified?'':' · confirm')+'</span>';
}
function card(o){
  const tag = isNew(o)?' <span class="new-tag">New</span>':'';
  return '<article class="opp" id="opp-'+esc(o.id||'')+'"><div><span class="kind">'+esc(LABEL[o.type]||o.type)+' · '+esc(o.level)+tag+'</span>'+
    '<h3>'+esc(o.title)+'</h3><p class="who">'+esc(o.provider)+' · '+esc(o.where)+'</p>'+
    (o.funding?'<p class="fund"><b>Covers:</b> '+esc(o.funding)+'</p>':'')+
    (o.fit?'<p class="fit"><b>Good for:</b> '+esc(o.fit)+'</p>':'')+
    (o.deadline_note?'<p class="note">'+esc(o.deadline_note)+'</p>':'')+
    '</div><div class="side">'+badge(o)+
    '<a class="btn btn-line" href="'+esc(o.url)+'" target="_blank" rel="noopener">Official page<svg class="icon" aria-hidden="true"><use href="#i-arrow-up-right"/></svg></a>'+
    (o.id?'<button type="button" class="copy" data-id="'+esc(o.id)+'" aria-label="Copy a link to this opportunity"><svg class="icon" aria-hidden="true"><use href="#i-copy"/></svg>Copy link</button>':'')+
    '</div>'+
    (o.eligibility&&o.eligibility.length?'<details><summary>Who can apply</summary><ul>'+o.eligibility.map(e=>'<li>'+esc(e)+'</li>').join('')+'</ul>'+(o.fields?'<p class="note">Fields: '+esc(o.fields)+'</p>':'')+'</details>':'')+
    '</article>';
}

const data = JSON.parse(readFileSync(join(root,'data/opportunities.json'),'utf8'));
const open = (data.items||[])
  .filter(o => !o.deadline || days(o.deadline) >= 0)
  .sort((a,b)=> a.deadline&&b.deadline ? (a.deadline<b.deadline?-1:1) : a.deadline?-1 : b.deadline?1 : 0);

const cardsHtml = open.map(card).join('\n');

const jsonld = {
  '@context':'https://schema.org','@type':'ItemList',
  name:'Scholarships and opportunities for Ghanaians and Africans',
  url:`${SITE}/opportunities`, numberOfItems:open.length,
  itemListElement: open.map((o,i)=>({
    '@type':'ListItem', position:i+1,
    url:`${SITE}/opportunities#opp-${o.id}`, name:o.title
  }))
};
const jsonldTag = '<script type="application/ld+json">'+JSON.stringify(jsonld)+'<\/script>';

let html = readFileSync(join(root,'opportunities.html'),'utf8');
const between = (s, a, b, repl) => {
  const i = s.indexOf(a), j = s.indexOf(b);
  if(i<0||j<0) throw new Error('Markers not found: '+a+' / '+b);
  return s.slice(0, i+a.length) + repl + s.slice(j);
};
html = between(html, '<!--OPPS:START-->', '<!--OPPS:END-->', '\n'+cardsHtml+'\n');
html = between(html, '<!--OPPS-JSONLD:START-->', '<!--OPPS-JSONLD:END-->', '\n'+jsonldTag+'\n');
writeFileSync(join(root,'opportunities.html'), html);

console.log(`Baked ${open.length} opportunities into opportunities.html (ItemList + static cards).`);
