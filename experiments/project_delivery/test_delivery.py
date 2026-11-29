"""Validate the derived delivery against real source records, without running them."""
import csv
import gzip
import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'项目交付'


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


class DeliveryTest(unittest.TestCase):
    def test_recorded_input_files_still_match(self):
        for relative,item in load(OUT/'归档验收.json')['inputs'].items():
            self.assertEqual(sha(ROOT/relative),item['sha256'],relative)

    def test_generated_artifact_hashes_match(self):
        for relative,item in load(OUT/'归档验收.json')['artifacts'].items():
            self.assertEqual(sha(OUT/relative),item['sha256'],relative)

    def test_all_internal_markdown_links_resolve(self):
        for path in OUT.rglob('*.md'):
            if 'GitHub发布' in path.parts:continue
            for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
                if '://' in link or link.startswith('#'):continue
                self.assertTrue((path.parent/link.split('#')[0]).exists(),(path,link))

    def test_grpo_pairing_and_native_gold_are_separate(self):
        data=rows(OUT/'04_核心结果表/grpo20-paired.csv')
        self.assertEqual(len(data),6)
        self.assertEqual({(r['panel'],r['arm'],r['correct'],r['denominator']) for r in data},
            {(p,a,str(c),str(n)) for p,c,n in [('old24-home',19,24),('recovery36-home',26,36),('recovery36-checkout',27,36)] for a in ['sft','grpo']})
        self.assertTrue(all(int(r['native_strict_gold'])<int(r['correct']) for r in data))

    def test_sft_results_are_checkout_not_missing_home(self):
        data=rows(OUT/'04_核心结果表/sft-mix-by-cell.csv')
        self.assertEqual({r['start'] for r in data},{'checkout'})
        self.assertEqual([int(r['correct']) for r in data if r['cohort']=='fresh' and r['cell']=='all'],[12,26,29])

    def test_trace_excerpts_match_real_trace_hash_and_actions(self):
        for path in (OUT/'06_典型轨迹').glob('*.json'):
            d=load(path);original=ROOT/d['source_trace'];r=load(ROOT/d['source_result'])
            self.assertFalse(d['synthetic']);self.assertFalse(r['synthetic'])
            self.assertEqual(sha(original),d['source_trace_sha256'])
            self.assertEqual(d['source_trace_sha256'],r['trace_sha256'])
            raw=json.loads(gzip.decompress(original.read_bytes()))
            self.assertEqual([(s['tool'],s['args']) for s in d['steps']],[(s['tool'],s['args']) for s in raw['steps']])
            self.assertEqual(d['score'],r['score'])

    def test_six_png_and_six_svg_exist_with_substantial_content(self):
        self.assertEqual(len(list((OUT/'05_图表').glob('*.png'))),6)
        self.assertEqual(len(list((OUT/'05_图表').glob('*.svg'))),6)
        for p in (OUT/'05_图表').glob('*.png'):
            self.assertEqual(p.read_bytes()[:8],b'\x89PNG\r\n\x1a\n');self.assertGreater(p.stat().st_size,20000)

    def test_full_checkpoint_is_not_claimed_as_locally_backed_up(self):
        data=rows(OUT/'03_模型与备份清单.csv');remote=[r for r in data if r['artifact']=='remote_only_model_or_full_checkpoint']
        self.assertEqual(len(remote),2)
        self.assertTrue(all(r['local_status']=='NO_COMPLETE_LOCAL_COPY' for r in remote))
        self.assertTrue(all(r['full_state_backup']=='False' for r in data))

    def test_failed_smokes_remain_failed(self):
        data={r['run']:r for r in rows(OUT/'02_实验台账.csv')}
        self.assertEqual(data['quota-v7']['status'],'FAILED_ONE_UPDATE')
        self.assertEqual(data['quota-v8']['status'],'FAILED_ONE_UPDATE')
        self.assertEqual(data['signal-audit']['status'],'CPU_CANDIDATE_NOT_INTEGRATED')


if __name__=='__main__':unittest.main()
