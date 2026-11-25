"""Finalize locked comparisons and fresh confirmation after both online trials."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont

from omi_hil_rl.hil.exchange import atomic_json
from omi_hil_rl.hil.networks import load_actor
from omi_hil_rl.training.shapeforge_config import sha256
from omi_hil_rl.training.shapeforge_train import action_from_actor
from omi_hil_rl.training.contact_intervention_study import settings,evaluate_once
from omi_hil_rl.training.contact_study_env import StudyEnv
from omi_shapeforge.sim.contact_robot_validate import panel


def video(actor,cfg,seed,output,label):
    output.mkdir(exist_ok=False);env=StudyEnv(cfg);frames=[];trace=[]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    try:
        obs,info=env.reset(seed=seed,options={'joint_offset':np.random.default_rng(seed).uniform(-.0005,.0005,7)})
        for step in range(cfg.base.max_steps):
            action=action_from_actor(actor,obs,'cuda',True);obs,_,term,trunc,info=env.step(action)
            frame=Image.fromarray(panel(env,info,'vision policy',step+1));draw=ImageDraw.Draw(frame)
            draw.rectangle((0,0,1024,36),fill='#101821');draw.text((12,8),f'{label} | NO TAKEOVER | seed {seed}',font=font,fill='white')
            frames.append(np.asarray(frame));trace.append(dict(step=step+1,action=action.tolist(),**{k:info[k] for k in ['is_success','insertion_depth_mm','alignment_angle_rad','contact_force_N']}))
            if term or trunc or info['contact_force_N']>10:break
        result=dict(is_success=bool(info['is_success'] and info['contact_force_N']<=10),seed=seed,teacher_interventions=0,trace=trace)
        atomic_json(output/'report.json',result);imageio.imwrite(output/'final.png',frames[-1])
        process=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pixel_format','rgb24','-video_size','1024x576','-framerate','10','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'policy.mp4')],stdin=subprocess.PIPE)
        for frame in frames:process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():raise RuntimeError('video encoding failed')
        return result
    finally:env.close()


def finalize(root):
    p,cfg=settings(root);out=root/'final_comparison';out.mkdir(exist_ok=True)
    reports={};candidates=[]
    for name,validation,checkpoint in [('bc_rotation10',root/'bc_rotation10/validation_closed_loop/report.json',root/'bc_rotation10/actor.pt'),
        ('rl',root/'rl/validation_20/report.json',root/'rl/actor.pt'),('rl_bounded',root/'rl_bounded/validation_20/report.json',root/'rl_bounded/actor.pt')]:
        if name.startswith('rl'):
            history=json.loads((root/name/'history.json').read_text())
            if len(history)!=20:raise ValueError('both twenty-episode runs must finish')
        r=json.loads(validation.read_text());force=float(np.mean([x['peak_contact_force_N'] for x in r['cases']]))
        candidates.append((-r['success_rate'],r['mean_angle_rad'],force,name,checkpoint))
    winner=min(candidates);selected=winner[3];checkpoint=winner[4]
    choice=dict(selected=selected,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
        basis='pre-registered validation-only criteria; never test scores',candidates=[dict(name=x[3],validation_success=-x[0],mean_angle=x[1],mean_force=x[2]) for x in candidates])
    atomic_json(out/'selection.json',choice)
    actor,_,_=load_actor(checkpoint,cfg.replay_contract(),'cuda')
    fresh=[800,801,802,803]
    selected_result=evaluate_once(actor,cfg,fresh,'cuda',out/'fresh_selected',render=True)
    if selected=='bc_rotation10':
        baseline_result=selected_result
    else:
        bc,_,_=load_actor(root/'bc_rotation10/actor.pt',cfg.replay_contract(),'cuda')
        baseline_result=evaluate_once(bc,cfg,fresh,'cuda',out/'fresh_bc_reference',render=True)
    if selected=='rl':
        rl_reference_result=selected_result
    else:
        rl_reference,_,_=load_actor(root/'rl/actor.pt',cfg.replay_contract(),'cuda')
        rl_reference_result=evaluate_once(rl_reference,cfg,fresh,'cuda',out/'fresh_rl_reference',render=True)
    for name,path in [('bc',root/'rl/final_test_bc/report.json'),('rl',root/'rl/final_test_rl/report.json'),
                      ('rl_bounded',root/'rl_bounded/final_test_rl/report.json'),
                      ('bc_same_data',root/'bc_same_intervention_data/final_test/report.json')]:
        reports[name]=json.loads(path.read_text())
    main=json.loads((root/'rl/report.json').read_text());bounded=json.loads((root/'rl_bounded/report.json').read_text())
    result=dict(selection=choice,paired_test_700_703=reports,fresh_800_803=dict(selected=selected_result,bc_reference=baseline_result,rl_reference=rl_reference_result),
        runs={'rl':main,'rl_bounded':bounded},
        limits=['small test sets, fixed scene and +/-0.0005rad resets','rule interventions are privileged training aids','BC-only control reuses final retained data, not identical chronology','bounded variant changes exploration and rotation anchor together'])
    atomic_json(out/'report.json',result)
    if not (out/'rl_success_video').exists():
        successful=[x for x in reports['rl']['cases'] if x['is_success']]
        if successful:
            rl,_,_=load_actor(root/'rl/actor.pt',cfg.replay_contract(),'cuda')
            video(rl,cfg,successful[0]['seed'],out/'rl_success_video','LEARNED RL after 20 episodes')
    plot(root,result)
    return result


def plot(root,report):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams['font.family']=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,3,figsize=(16,4.7),layout='constrained')
    names=['bc','rl','rl_bounded','bc_same_data'];labels=['加权BC','20回合RL','有界探索＋旋转约束RL','等数据额外BC']
    scores=[sum(x['is_success'] for x in report['paired_test_700_703'][n]['cases']) for n in names]
    axs[0].bar(range(4),scores,color=['#387ab8','#32906a','#8755a5','#999999']);axs[0].set_xticks(range(4),labels,rotation=15)
    for i,n in enumerate(scores):axs[0].text(i,n+.08,f'{n}/4',ha='center')
    axs[0].set(ylim=(0,4.6),ylabel='无接管成功回合数',title='预先指定的4个测试初态')
    for key,label in [('rl','随机采样RL'),('rl_bounded','有界探索＋旋转约束')]:
        h=report['runs'][key]['episodes'];axs[1].plot([x['episode'] for x in h],[100*x['intervention_fraction'] for x in h],marker='o',ms=3,label=label)
        xs=[0,5,10,20];ys=[1.]
        for count in xs[1:]:ys.append(json.loads((root/key/f'validation_{count:02d}/report.json').read_text())['success_rate'])
        axs[2].plot(xs,ys,marker='o',label=label)
    axs[1].set(xlabel='在线训练回合',ylabel='规则接管动作占比 / %',title='训练成功可能包含接管');axs[1].legend(fontsize=8)
    axs[2].set(xlabel='在线训练回合',ylabel='无接管验证成功率',ylim=(-.05,1.05),title='验证集：每次2个初态');axs[2].legend(fontsize=8)
    for ax in axs:ax.grid(axis='y',alpha=.2)
    fig.suptitle('10回合BC＋20回合带接管RL：模型、碰撞和几何成功条件保持固定',fontsize=14)
    fig.supxlabel('固定仿真、小范围初态；每组测试4例。额外BC对照复用最终保留数据，训练时序并不相同。',fontsize=9)
    fig.savefig(root/'final_comparison/comparison.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    result=finalize(a.root)
    print(json.dumps({'selected':result['selection']['selected'],'paired_success':{k:v['success_rate'] for k,v in result['paired_test_700_703'].items()},
                      'fresh_selected_success':result['fresh_800_803']['selected']['success_rate']},indent=2))


if __name__=='__main__':main()
