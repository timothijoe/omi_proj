from omi_hil_rl.training.hierarchical_insertion.failure_curriculum import FailureCurriculum

def test_no_outcome_fabrication_and_level_bounds():
 c=FailureCurriculum()
 for _ in range(6):c.observe(True)
 assert c.level==2 and sum(c.recent)==0
 for _ in range(30):c.observe(True)
 assert c.level==3
 for _ in range(30):c.observe(False)
 assert c.level==0 and sum(c.recent)==6

def test_one_third_failure_retains_level():
 c=FailureCurriculum()
 for success in [True,True,False]*4:c.observe(success)
 assert c.level==1 and c.completed==12 and sum(c.recent)==2
