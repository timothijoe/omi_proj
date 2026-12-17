import numpy as np
from unittest.mock import patch
from omi_hil_rl.training.hierarchical_insertion.finite_retry import FiniteRetryEnv
from omi_hil_rl.training.hierarchical_insertion.failure_curriculum import FailureCurriculumEnv

def test_budget_failure_is_terminal_not_bootstrap_and_preserves_intermediate_steps():
 e=FiniteRetryEnv.__new__(FiniteRetryEnv);e.info={'failure':'timeout'};e.audit_stage='sac_training';e.outcomes=[{'failure':'timeout'}];e._potential=lambda i:-.7;e._info=lambda :dict(e.info);logs=[];e._record=lambda *a,**k:logs.append(k)
 with patch.object(FailureCurriculumEnv,'step',return_value=({},.001,False,True,{})):
  _,r,term,trunc,info=e.step(np.zeros(6))
 assert term and not trunc and info['TimeLimit.truncated'] is False
 assert np.isclose(r,.001-5+.995*.7) and info['failure']=='task_time_budget_exhausted'
 assert len(logs)==1
 with patch.object(FailureCurriculumEnv,'step',return_value=({},.1,False,False,{})):
  _,r,t,tr,_=e.step(np.zeros(6))
 assert r==.1 and not t and not tr and len(logs)==1
