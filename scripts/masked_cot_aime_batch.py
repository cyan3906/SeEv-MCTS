import json
from pathlib import Path
from openai import OpenAI
INPUT=Path('/home/jncsnlp4/SSD2/ZJJ/VReST/data/aime_mask5.json')
OUT=Path('/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/masked_cot_qwen25/aime_mask5')
MODEL='/home/jncsnlp4/SSD2/model/Qwen2.5-7b-Instruct'
def main():
 rows=json.load(open(INPUT)); client=OpenAI(base_url='http://127.0.0.1:8010/v1',api_key='EMPTY'); OUT.mkdir(parents=True,exist_ok=True)
 for mask in (2,3):
  result=[]
  for row in rows:
   context='\n'.join(f'Step {i+1}: {q}\nVerified answer: {a}' for i,(q,a) in enumerate(row['steps'][:-mask]))
   prompt=f'Continue this verified AIME solution. The last {mask} steps are hidden. Derive them yourself and end with FINAL: followed by the exact integer answer. Problem: {row["problem"]}\nVerified steps:\n{context}'
   text=client.chat.completions.create(model=MODEL,messages=[{'role':'user','content':prompt}],temperature=0.0,max_tokens=800).choices[0].message.content or ''
   result.append({'id':row['id'],'gold':row['gold'],'mask':mask,'output':text})
   json.dump(result,open(OUT/f'results_mask{mask}.json','w'),indent=2,ensure_ascii=False); print(mask,row['id'],flush=True)
if __name__=='__main__': main()
