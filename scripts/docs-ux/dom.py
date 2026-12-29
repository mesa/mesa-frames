import re,html,sys
for f in sys.argv[1:]:
    t=open(f,encoding='utf8').read()
    t=re.sub(r'(?s)<(script|style).*?</\1>','',t); t=re.sub(r'<[^>]+>','',t); t=html.unescape(t)
    t=re.sub(r'\n\s*\n+','\n',t); open(f+'.txt','w',encoding='utf8').write(t)
