import re,glob,subprocess,concurrent.futures as cf,html,sys
from urllib.parse import urljoin
src=sys.argv[1]
links={}
for f in glob.glob(src+'/*.md')+glob.glob(src+'/docs/**/*.md',recursive=True)+glob.glob(src+'/docs/**/*.py',recursive=True)+glob.glob(src+'/docs/**/*.rst',recursive=True)+glob.glob(src+'/examples/**/*.md',recursive=True)+glob.glob(src+'/benchmarks/*.md'):
    if 'CHANGELOG' in f: continue
    for l in re.findall(r'https?://[^\s)>"\'`\]}]+',open(f,encoding='utf8').read()): links.setdefault(l,set()).add(f[len(src)+1:])
base='https://mesa.github.io/mesa-frames/'
pages={'home_.html':base}
for p in ['user-guide/0_getting-started/','user-guide/1_classes/','tutorials/2_introductory_tutorial/','tutorials/3_advanced_tutorial/','tutorials/4_datacollector/','api/index.html','api/reference/agents/index.html','api/reference/model.html','api/reference/space/index.html','api/reference/datacollector.html','contributing/','roadmap/']: pages['home_'+p.replace('/','_')+'.html']=base+p
for f,u in pages.items():
    for l in re.findall(r'(?:href|src)="([^"#]+)',open(f,encoding='utf8').read()):
        if l.startswith(('mailto','data:','javascript')):continue
        l=urljoin(u,html.unescape(l))
        if l.startswith('http') and '/edit/' not in l and '/generated/' not in l: links.setdefault(l,set()).add('LIVE '+u[len(base):])
def chk(l):
    r=subprocess.run(['curl','-sL','-o','nul','-m','25','-A','Mozilla/5.0','-w','%{http_code}',l],capture_output=True,text=True); return l,r.stdout
with cf.ThreadPoolExecutor(8) as ex:
    n=0
    for l,c in ex.map(chk,links):
        n+=1
        if c!='200': print(c,l,sorted(links[l])[:4])
print('checked',n)
