import hashlib,json,unittest
from pathlib import Path
import pandas as pd
from adapt import empty,parse,version_labels
from replay import decision,portable_release,balance,SOURCE_SHA

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.item=dict(repo_full='a/b',project='p',fixed_commit='abc1234',
            issue_url='https://github.com/a/b/issues/1',commit_date='2011-01-01')
        self.meta=empty()
    def test_frozen(self):
        self.assertEqual(hashlib.sha256(Path(__file__).with_name('dsn_frozen.py').read_bytes()).hexdigest(),SOURCE_SHA)
    def test_no_issue_override(self):
        self.item['issue_url']=''
        self.assertEqual(decision(self.item,self.meta,'2010-01-01',[])[0],'unknown')
        self.assertEqual(decision(self.item,self.meta,'2012-01-01',[]),('pre-release','Fallback: commit before first release'))
        self.assertEqual(decision(self.item,self.meta,None,[])[0],'pre-release')
        self.item['commit_date']=None
        self.assertEqual(decision(self.item,self.meta,None,[])[0],'unknown')
    def test_known_url_failed_metadata_is_different(self):
        self.assertEqual(decision(self.item,self.meta,'2010-01-01',[]),('post-release','Fallback by date: commit ≥ first release'))
    def test_early_date_precedence(self):
        self.meta.update(issue_created_at='2009-01-01',issue_labels='regression',issue_full_body='version 3.2')
        self.assertEqual(decision(self.item,self.meta,'2010-01-01',[]),('pre-release','Issue created before the first stable release'))
    def test_preserve_beta_rule(self):
        self.meta['issue_full_body']='version 3.2 beta'
        self.assertEqual(decision(self.item,self.meta,'2010-01-01',[]),('post-release','Detected stable numeric version in issue text'))
    def test_member_without_contributor_entry(self):
        self.meta.update(issue_author='alice',issue_author_assoc='MEMBER',issue_labels='bug')
        self.assertEqual(decision(self.item,self.meta,None,[])[1],'Non-contributor author with bug/defect label')
    def test_foreign_identity_not_a_github_handle(self):
        body=json.dumps({'fields':{'created':'2010-01-01','reporter':{'name':'alice'},'description':'abc','issuetype':{'name':'Bug'}}})
        r=parse('https://issues.apache.org/jira/rest/api/2/issue/A-1',body)
        self.assertIsNone(r['issue_author']);self.assertTrue(r['foreign_author_present'])
    def test_php_versions(self):
        self.assertEqual(version_labels('5.4.0beta2'),['beta'])
        self.assertEqual(version_labels('5.3.8'),['affects: 5.3.8'])
        self.assertEqual(version_labels('5.4.0'),['affects: 5.4.0'])
        self.assertEqual(version_labels('4CVS, 5CVS'),['snapshot'])
    def test_no_future_stable_affects(self):
        body=json.dumps({'fields':{'created':'2010-01-01','description':'x','versions':[{'name':'1.0','released':True,'releaseDate':'2011-01-01'}]}})
        self.assertNotIn('affects:',parse('https://issues.apache.org/jira/rest/api/2/issue/A-1',body)['issue_labels'])
    def test_upper_bound_is_not_first(self):
        h={'p':{'date':'2012-01-01','kind':'upper_bound'}}
        self.assertIsNone(portable_release(self.item,self.meta,'2015-01-01',h)[0])
        h['p']['kind']='first_stable'
        self.assertEqual(portable_release(self.item,self.meta,None,h)[0],'2012-01-01')
        h['p'].update(date='2000-01-01',kind='upper_bound')
        self.assertEqual(portable_release(self.item,self.meta,None,h)[0],'2000-01-01')
    def test_whole_group_balance(self):
        f=pd.DataFrame({'row_id':list('abcdefghi'),'label':[0,0,0,1,1,1,1,1,1],
            'dependency_group':['a','a','b','c','c','d','e','f','g']})
        out=balance(f)
        self.assertGreaterEqual(out.label.mean(),.4);self.assertLessEqual(out.label.mean(),.6)
        for g,s in f.groupby('dependency_group'):
            self.assertIn(len(out[out.dependency_group.eq(g)]),[0,len(s)])
        self.assertEqual(out.row_id.tolist(),balance(f).row_id.tolist())
    def test_upper_bound_cannot_prove_pre_via_commit(self):
        self.meta['issue_created_at']='2020-01-01'
        h={'p':{'date':'2015-01-01','kind':'upper_bound'}}
        self.assertIsNone(portable_release(self.item,self.meta,None,h)[0])
    def test_same_day_release_has_no_invented_time(self):
        h={'p':{'date':'2011-01-01','kind':'first_stable'}}
        self.assertIsNone(portable_release(self.item,self.meta,None,h)[0])

if __name__=='__main__':unittest.main()
