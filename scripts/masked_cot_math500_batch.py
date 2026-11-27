import json
import re
from pathlib import Path
from openai import OpenAI

INPUT=Path('/home/jncsnlp4/SSD2/ZJJ/VReST/data/math500_mask10.json')
OUT=Path('/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/masked_cot_qwen25/math500_mask10')
MODEL='/home/jncsnlp4/SSD2/model/Qwen2.5-7b-Instruct'

def main():
    rows=json.load(open(INPUT)); client=OpenAI(base_url='http://127.0.0.1:8010/v1',api_key='EMPTY'); OUT.mkdir(parents=True,exist_ok=True)
    for mask in (2,3):
        result=[]
        for row in rows:
            visible=row['steps'][:-mask]; context='\n'.join(f'Step {i+1}: {q}\nVerified answer: {a}' for i,(q,a) in enumerate(visible))
            prompt=(f'You are solving a math problem. The following earlier subproblem answers were independently verified correct. '
                    f'The final {mask} steps are hidden. Continue the proof/calculation yourself and end with FINAL: followed by the exact answer. '
                    f'Do not assume the hidden answers.\n\nProblem: {row["problem"]}\n\nVisible verified steps:\n{context}\n\nContinue now.')
            text=client.chat.completions.create(model=MODEL,messages=[{'role':'user','content':prompt}],temperature=0.0,max_tokens=700).choices[0].message.content or ''
            final=text.split('FINAL:')[-1].strip().splitlines()[0] if 'FINAL:' in text else ''
            result.append({'id':row['id'],'gold':row['gold'],'mask':mask,'visible_steps':visible,'hidden_steps':row['steps'][-mask:],'output':text,'final':final})
            json.dump(result,open(OUT/f'results_mask{mask}.json','w'),indent=2,ensure_ascii=False)
            print('mask',mask,row['id'],'final',final,flush=True)
    json.dump({'total':len(rows),'masks':[2,3]},open(OUT/'manifest.json','w'),indent=2)
if __name__=='__main__': main()
