"""One static three-view set -> candidate T_E_A; no camera/robot access.
Uses frozen geometry/head mapping and reference marker appearance. Never edits
active calibration files. The caller owns quality-gated, between-episode updates.
"""
from pathlib import Path
import argparse,hashlib,json,time
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ..vision.three_camera import ThreeCameraProjector,DEFAULT_PROFILE,REPO
from ..geometry.cameras import head_stereo_project
from ..geometry.se3 import inverse,as_transform

class RegraspEstimator:
    """Appearance identifies the marker; physical edges validate one 3D grasp.

    D, T_A_M and measured dimensions stay fixed. Affine image matching is an
    initializer only: it is never used to warp an output outline or the 3D model.
    """
    def __init__(self,profile=DEFAULT_PROFILE,*,appearance_reference=None,appearance_reference_sha256=None,_allow_fallback=True):
        self.proj=ThreeCameraProjector(profile)
        self.C=inverse(self.proj.wrist.T_F_C)@self.proj.arm.T_F_E
        self.reference=self._initial_templates()
        self.marker=next(p for n,p,_ in self.proj.paths if n=='marker')[[3,0,1,2]]
        self.appearance_reference=None
        self.appearance_fallback=None
        self.wrist_perspective_initialization=False
        if appearance_reference is not None:
            path=Path(appearance_reference);digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if appearance_reference_sha256 is not None and digest!=appearance_reference_sha256:
                raise ValueError('appearance reference manifest hash mismatch')
            document=json.loads(path.read_text())
            if document.get('schema')!='attention-marker-appearance-reference-v1':raise ValueError('unsupported appearance reference')
            perspective=document.get('wrist_perspective_initialization',False)
            if type(perspective) is not bool:raise ValueError('explicit boolean wrist perspective initialization required')
            self.wrist_perspective_initialization=perspective
            if document.get('profile_sha256')!=hashlib.sha256(self.proj.profile_path.read_bytes()).hexdigest():
                raise ValueError('appearance reference camera profile mismatch')
            def verified(entry):
                source=Path(entry['path'])
                if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('appearance reference source hash mismatch')
                return source
            request=json.loads(verified(document['source_request']).read_text())
            result=json.loads(verified(document['source_result']).read_text())
            if hashlib.sha256(Path(request['profile']).read_bytes()).hexdigest()!=document['profile_sha256']:
                raise ValueError('appearance reference source camera profile mismatch')
            if result.get('quality_passed') is not True or result.get('geometry_or_head_mapping_refitted') is not False:
                raise ValueError('appearance reference requires an accepted fixed-geometry source pose')
            views=document['override_views']
            if not views or len(set(views))!=len(views) or not set(views)<=set(self.reference):raise ValueError('invalid appearance reference views')
            images={name:verified(entry) for name,entry in document['source_images'].items()}
            if set(images)!=set(self.reference) or any(images[n].resolve()!=Path(request['images'][n]).resolve() for n in images):
                raise ValueError('appearance reference image provenance mismatch')
            prior=self.proj.T_E_A.copy();self.proj.T_E_A=as_transform(result['T_E_A']);self.proj.T_Cw_A=self.C@self.proj.T_E_A
            corners=self.proj.project(self.marker,request['q_deg'])
            for name in views:
                image=cv2.imread(str(images[name]),0);p=corners[name]
                if image is None:raise ValueError('appearance reference image unavailable')
                lo=np.floor(p.min(0)-3).astype(int);hi=np.ceil(p.max(0)+3).astype(int);x,y=lo;X,Y=hi
                if min(x,y)<0 or X>image.shape[1] or Y>image.shape[0] or X<=x or Y<=y:raise ValueError('appearance reference outside source image')
                self.reference[name]=(image[y:Y,x:X],p-lo)
            self.proj.T_E_A=prior;self.proj.T_Cw_A=self.C@prior
            self.appearance_reference=dict(path=str(path.resolve()),sha256=digest,views=views)
            fallback=document.get('calibration_fallback')
            if fallback is not None:
                if not _allow_fallback:raise ValueError('nested calibration fallback is not allowed')
                # A second independently accepted appearance may initialize the
                # same physical-edge fit. It never replaces a successful result
                # or bypasses the edge, stereo, body, or pose quality checks.
                fallback_path=verified(fallback)
                self.appearance_fallback=RegraspEstimator(profile,
                    appearance_reference=fallback_path,
                    appearance_reference_sha256=fallback['sha256'],_allow_fallback=False)
        self.features=[]
        for side in [1,-1]:
            for label,y,z in [('main',4.75,np.linspace(-8,-44,14)),('cap',6.95,np.linspace(-56,-69,9))]:
                self.features.append((label+str(side),np.c_[np.full_like(z,side*9.1),np.full_like(z,y),z]/1000,np.array([0,0,.001])))
        x=np.linspace(-5.5,5.5,13)
        self.features.append(('rear_B',np.c_[x,np.full_like(x,6.29),np.full_like(x,-70.6)]/1000,np.array([.001,0,0])))
        self.features=[(name,self.proj.geometry_points_to_a(p),self.proj.T_A_geometry[:3,:3]@direction)
                       for name,p,direction in self.features]
        st=self.proj.arm.model
        self._M=np.asarray(st.arms['left']['observation_from_mdh_T'])
        self._centers=np.asarray(st.kernel_centers);self._coeff=np.asarray(st.kernel_coefficients)
        self._length=st.kernel_length;self._Ps=np.asarray(st.projections)
        # Same inverse affine/Gaussian map as head_stereo_project, vectorized.
        test=np.array([[.62,.31,.06],[.64,.32,.02],[.60,.30,.08]])
        np.testing.assert_allclose(self._head_project(test),head_stereo_project(st,test),atol=1e-7,rtol=0)

    def _head_project(self,p):
        corrected=p@self._M[:3,:3].T+self._M[:3,3];cam=corrected.copy()
        for _ in range(20):
            d=self._centers[None]-cam[:,None]
            w=np.exp(-.5*np.sum(d*d,axis=-1)/self._length**2)
            cam=corrected-w@self._coeff
        out=[]
        for matrix in self._Ps:
            h=np.c_[cam,np.ones(len(cam))]@matrix.T;out.append(h[:,:2]/h[:,2:])
        return np.c_[*out]

    def _localize(self,image,name,pred,*,perspective=False):
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);template,c=self.reference[name]
        lo=np.maximum(np.floor(pred.min(0)-60).astype(int),0);hi=np.minimum(np.ceil(pred.max(0)+60).astype(int),gray.shape[::-1]);x,y=lo;X,Y=hi;search=gray[y:Y,x:X]
        best=(-1,None,None)
        for scale in np.linspace(.8,1.35,24):
            t=cv2.resize(template,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            if search.shape[0]<t.shape[0] or search.shape[1]<t.shape[1]:continue
            _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(search,t,cv2.TM_CCOEFF_NORMED))
            if score>best[0]:best=(score,scale,np.array(loc)+lo)
        score,scale,loc=best
        minimum=.8 if name=='wrist' else .7
        affine=np.array([[scale,0,0],[0,scale,0]],np.float32)
        # Preserve the original successful initializer exactly. For a weak
        # scale-only wrist match, allow different horizontal/vertical scales:
        # perspective changes the marker's aspect ratio between grasps. This
        # only initializes the existing affine refinement, without lowering
        # appearance thresholds or changing physical geometry checks.
        if score<minimum and name=='wrist':
            for sx in np.linspace(.8,1.35,24):
                for sy in np.linspace(.8,1.35,24):
                    t=cv2.resize(template,None,fx=sx,fy=sy,interpolation=cv2.INTER_CUBIC)
                    if search.shape[0]<t.shape[0] or search.shape[1]<t.shape[1]:continue
                    _,candidate,_,position=cv2.minMaxLoc(cv2.matchTemplate(search,t,cv2.TM_CCOEFF_NORMED))
                    if candidate>score:
                        score,loc=candidate,np.array(position)+lo
                        affine=np.array([[sx,0,0],[0,sy,0]],np.float32)
        if score<minimum:raise ValueError(f'{name}: weak marker match {score:.3f}')
        p=np.c_[c,np.ones(4)]@affine.T+loc
        lo=np.maximum(np.floor(p.min(0)-15).astype(int),0);hi=np.minimum(np.ceil(p.max(0)+15).astype(int),gray.shape[::-1]);x,y=lo;X,Y=hi
        warp=affine.copy();warp[:,2]+=loc-np.array([x,y])
        if perspective:warp=np.vstack([warp,[0,0,1]]).astype(np.float32)
        ecc,warp=cv2.findTransformECC(template.astype(np.float32)/255,gray[y:Y,x:X].astype(np.float32)/255,warp,cv2.MOTION_HOMOGRAPHY if perspective else cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,150,1e-6),None,3)
        # Blur and illumination change pixel similarity. Geometric checks below
        # are mandatory even when this initializer is nearly perfect.
        if ecc<.75:raise ValueError(f'{name}: marker initialization ambiguous {ecc:.3f}')
        if perspective:
            hom=np.c_[c,np.ones(4)]@warp.T
            if np.any(hom[:,2]<=.05):raise ValueError(name+': invalid perspective denominator')
            quad=hom[:,:2]/hom[:,2:]+lo
            if (not np.isfinite(quad).all() or ecc<.9
                    or not cv2.isContourConvex(quad.astype(np.float32))
                    or np.max(np.linalg.norm(quad-p,axis=1))>6):
                raise ValueError(name+': unreliable perspective initialization')
        else:quad=np.c_[c,np.ones(4)]@warp.T+lo
        if cv2.contourArea(quad.astype(np.float32),oriented=True)<20:raise ValueError(name+': invalid marker initialization')
        return quad,{'ncc':float(score),'ecc':float(ecc),'initial_scale_xy':np.diag(affine[:,:2]).tolist()}

    @staticmethod
    def _gradients(image):
        gray=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),.65)
        return cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)

    @staticmethod
    def _edge_points(gx,gy,u,normal,radius,positive=False):
        offset=np.arange(-radius,radius+.001,.05 if positive else .1)
        q=(u[:,None]+offset[None,:,None]*normal[:,None]).astype(np.float32)
        values=cv2.remap(gx,q[:,:,0],q[:,:,1],cv2.INTER_LINEAR)*normal[:,0,None]+cv2.remap(gy,q[:,:,0],q[:,:,1],cv2.INTER_LINEAR)*normal[:,1,None]
        if not positive:values=np.abs(values)
        ix=np.argmax(values,1);strength=values[np.arange(len(u)),ix];disp=offset[ix]
        valid=(strength>(15 if positive else 20))&(ix>1)&(ix<len(offset)-2)
        if not positive and valid.sum()>=4:valid&=np.abs(disp-np.median(disp[valid]))<1.2
        return valid,u+disp[:,None]*normal

    def estimate(self,images,q_deg,prior_T_E_A):
        try:
            return self._estimate_affine_references(images,q_deg,prior_T_E_A)
        except ValueError as exc:
            if (not getattr(self,'wrist_perspective_initialization',False)
                    or not str(exc).startswith(('wrist: insufficient black border ',
                                               'wrist: nonstraight or ambiguous marker border '))):
                raise
            reason=str(exc)
        # A rigid planar marker under a changed grasp may require a projective
        # initializer. Retry the original reference once; every physical edge
        # and shared-3D quality check remains mandatory. Do not retry a failed
        # 3D fit or replace any already accepted affine/reference result.
        try:result=self._estimate_single(images,q_deg,prior_T_E_A,wrist_perspective=True)
        except (ValueError,cv2.error) as exc:
            raise ValueError(f'{reason}; perspective initialization: {exc}') from exc
        result['wrist_perspective_attempt']=dict(primary_failure=reason,accepted=result['quality_passed'])
        return result

    def _estimate_affine_references(self,images,q_deg,prior_T_E_A):
        try:
            return self._estimate_single(images,q_deg,prior_T_E_A)
        except ValueError as exc:
            # Do not retry failed geometry, nonstraight borders, weak matching,
            # or unrelated errors with another reference until something passes.
            if self.appearance_fallback is None or not str(exc).startswith('wrist: insufficient black border '):
                raise
            primary_reason=str(exc)
        try:
            result=self.appearance_fallback._estimate_single(images,q_deg,prior_T_E_A)
        except ValueError as exc:
            raise ValueError(f'{primary_reason}; accepted-reference fallback: {exc}') from exc
        result['appearance_fallback_attempt']=dict(primary=self.appearance_reference,
            primary_reason=primary_reason,accepted=result['quality_passed'])
        return result

    def _estimate_single(self,images,q_deg,prior_T_E_A,*,wrist_perspective=False):
        tic=time.perf_counter();prior=as_transform(prior_T_E_A).copy();self.proj.T_E_A=prior;self.proj.T_Cw_A=self.C@prior
        BE=self.proj.arm.tcp(q_deg);prediction=self.proj.project(self.marker,q_deg);observed={};confidence={}
        for name in ['wrist','left','right']:
            if wrist_perspective and name=='wrist':
                observed[name],confidence[name]=self._localize(images[name],name,prediction[name],perspective=True)
            else:observed[name],confidence[name]=self._localize(images[name],name,prediction[name])
        # Triangulation initializes translation before searching body edges. An
        # old-grasp edge window misses the body after a legitimate ~1cm regrasp.
        pc=np.r_[observed['left'].mean(0),observed['right'].mean(0)]
        b=np.asarray(self.proj.arm.model.predict(pc)['xyz']);Di=inverse(self.proj.D);Ei=inverse(BE)
        pe=Ei[:3,:3]@(Di[:3,:3]@b+Di[:3,3])+Ei[:3,3]
        T0=prior.copy();T0[:3,3]=pe-T0[:3,:3]@self.marker.mean(0)
        def project(T,p,name):
            if name=='wrist':
                W=self.C@T;return self.proj.wrist.project(p@W[:3,:3].T+W[:3,3])
            B=self.proj.D@BE@T;u=self._head_project(p@B[:3,:3].T+B[:3,3]);return u[:,:2] if name=='left' else u[:,2:]
        T0=self._body_search_pose(T0,observed,project)
        T0_geometry=T0@self.proj.T_A_geometry
        observations=[];edge_straightness={};marker_modes={}
        for name in ['wrist','left','right']:
            gx,gy=self._gradients(images[name]);quad=observed[name]
            marker_start=len(observations)
            try:
                for k in range(4):
                    a,b=quad[k],quad[(k+1)%4];v=b-a;normal=np.array([v[1],-v[0]])/np.linalg.norm(v)
                    uv=a+np.linspace(.2,.8,18)[:,None]*v
                    valid,points=self._edge_points(gx,gy,uv,np.tile(normal,(len(uv),1)),3,True);points=points[valid]
                    if len(points)<5:raise ValueError(f'{name}: insufficient black border {k}')
                    centered=points-points.mean(0);_,_,vh=np.linalg.svd(centered)
                    straight=float(np.sqrt(np.mean((centered@vh[-1])**2)));edge_straightness[name+'/'+str(k)]=straight
                    if straight>.8:raise ValueError(f'{name}: nonstraight or ambiguous marker border {k}: {straight:.2f}px')
                    observations.append(dict(name=name,part='marker'+str(k),a=self.marker[k],b=self.marker[(k+1)%4],pixels=points))
                marker_modes[name]='physical-black-border'
            except ValueError:
                # A strongly matched complete pattern can identify corners even
                # where one small head-view border is blurred/occluded. Never
                # use this fallback for a lifted/ambiguous wrist marker.
                if name=='wrist' or confidence[name]['ecc']<.9:raise
                del observations[marker_start:]
                observations.append(dict(name=name,part='marker_corners',p=self.marker,pixels=quad))
                marker_modes[name]='strong-full-pattern-corners'
            for part,p,direction in self.features:
                u=project(T0,p,name);d=project(T0,p+direction,name)-u;normal=np.c_[-d[:,1],d[:,0]];normal/=np.linalg.norm(normal,axis=1)[:,None]
                valid,pixels=self._edge_points(gx,gy,u,normal,4)
                if valid.sum()>=4:observations.append(dict(name=name,part=part,p=p[valid],pixels=pixels[valid],normal=normal[valid]))
        observations.extend(self._additional_side_observations())
        def pose(z):
            # Keep the optimization/prior invariant under an object-origin change.
            T=T0_geometry.copy();T[:3,:3]=T0_geometry[:3,:3]@Rotation.from_rotvec(z[:3]).as_matrix();T[:3,3]+=z[3:]/1000
            return T@self.proj.T_geometry_A
        def parts(z):
            T=pose(z);r={}
            for o in observations:
                if o['part']=='marker_corners':
                    res=(project(T,o['p'],o['name'])-o['pixels']).ravel()
                elif o['part'].startswith('marker'):
                    u=project(T,np.array([o['a'],o['b']]),o['name']);d=u[1]-u[0];v=o['pixels']-u[0]
                    res=(d[0]*v[:,1]-d[1]*v[:,0])/np.linalg.norm(d)
                else:res=np.sum((project(T,o['p'],o['name'])-o['pixels'])*o['normal'],1)
                r[o['name']+'/'+o['part']]=res
            return r
        def residual(z):
            r=[]
            for name,v in parts(z).items():
                sigma=.45 if '/silhouette' in name else .7 if '/marker' in name else .8 if 'rear_B' in name else 1.2
                r.extend(v/sigma/np.sqrt(len(v))*(2 if 'marker_corners' in name else 1))
            return np.r_[r,z[:3]/np.radians(8),z[3:]/8]
        bound=np.r_[np.full(3,np.radians(8)),np.full(3,20.)]
        fit=least_squares(residual,np.zeros(6),bounds=(-bound,bound),x_scale='jac',loss='soft_l1',f_scale=1,max_nfev=100)
        T=pose(fit.x);near_bound=bool(np.any(abs(fit.x)>.98*bound))
        values=parts(fit.x);marker_rms={};body_rms={};body_count={}
        for name in ['wrist','left','right']:
            marker_values=[v for key,v in values.items() if key.startswith(name+'/marker')]
            body_values=[v for key,v in values.items() if key.startswith(name+'/') and '/marker' not in key and '/silhouette' not in key]
            marker_rms[name]=float(np.sqrt(np.mean(np.concatenate(marker_values)**2)))
            body_rms[name]=float(np.sqrt(np.mean(np.concatenate(body_values)**2))) if body_values else float('inf')
            body_count[name]=len(body_values)
        delta=(T[:3,3]-prior[:3,3])*1000
        passed=bool(fit.success and not near_bound and np.linalg.norm(delta)<30 and all(body_count[n]>=2 and body_rms[n]<2 and marker_rms[n]<(1.7 if n=='wrist' else 2) for n in marker_rms))
        # Held-out black bottom edge: report the local discrepancy without adding
        # it to the objective. The green pull tab may occlude it in some poses.
        holdout={};x=np.linspace(-3.5,3.5,17);p=np.c_[x,np.full_like(x,-2.35),np.full_like(x,-75.9)]/1000
        p=self.proj.geometry_points_to_a(p)
        for name in ['wrist','left','right']:
            gx,gy=self._gradients(images[name]);u=project(T,p,name);d=project(T,p+[.001,0,0],name)-u;normal=np.c_[-d[:,1],d[:,0]];normal/=np.linalg.norm(normal,axis=1)[:,None]
            valid,pixels=self._edge_points(gx,gy,u,normal,4)
            disp=np.sum((pixels-u)*normal,1)[valid]
            holdout[name]={'n':len(disp),'median_abs_offset_px':float(np.median(abs(disp))) if len(disp) else None,'used_for_fit':False,'occlusion_not_inferred':True}
        review_warnings=[{'wrist':'腕部','left':'头左','right':'头右'}[n]+f'：黑色端面下沿附近边缘偏差约 {v["median_abs_offset_px"]:.1f} px；请结合遮挡情况查看原图' for n,v in holdout.items() if v['n']>=6 and v['median_abs_offset_px']>2.5]
        return dict(quality_scope='localized marker and sampled metal edges; tail visibility needs visual review',appearance_reference=self.appearance_reference,review_warnings=review_warnings,T_E_A=T.tolist(),quality_passed=passed,method='shared-3d-physical-edges-v2',marker_rms_px=marker_rms,body_rms_px=body_rms,body_groups_per_view=body_count,
                    edge_group_rms_px={k:float(np.sqrt(np.mean(v*v))) for k,v in values.items()},marker_edge_straightness_px=edge_straightness,marker_observation_mode=marker_modes,held_out_tail=holdout,confidence=confidence,
                    delta_translation_tcp_mm=delta.tolist(),delta_rotation_a_deg=np.degrees(Rotation.from_matrix(prior[:3,:3].T@T[:3,:3]).as_rotvec()).tolist(),near_search_boundary=near_bound,
                    elapsed_seconds=time.perf_counter()-tic,geometry_or_head_mapping_refitted=False,
                    reason='ok' if passed else 'physical-edge fit, coverage or search range failed quality checks')

    @staticmethod
    def _initial_templates():
        ref=REPO/'local/roi/v2_20261110_094414'
        corners=json.loads((REPO/'local/insertion_v2/wrist_alignment_20261110/codex_analysis/marker_edge_pixels.json').read_text())
        templates={}
        for name,file in [('wrist','wrist_undistorted.png'),('left','head_left_rect.png'),('right','head_right_rect.png')]:
            image=cv2.imread(str(ref/file),0)
            if image is None:raise ValueError('marker reference unavailable: '+str(ref/file))
            p=np.array(corners[name]);lo=np.floor(p.min(0)-3).astype(int);hi=np.ceil(p.max(0)+3).astype(int);x,y=lo;X,Y=hi
            templates[name]=(image[y:Y,x:X],p-lo)
        return templates

    def _additional_side_observations(self):
        return ()

    def _body_search_pose(self,triangulated,observed,project):
        return triangulated

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--request',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args(argv)
    request=json.loads(args.request.read_text());images={n:cv2.imread(f) for n,f in request['images'].items()}
    profile=Path(request.get('profile',DEFAULT_PROFILE))
    profile_bytes=profile.read_bytes()
    if request.get('profile_sha256') and hashlib.sha256(profile_bytes).hexdigest()!=request['profile_sha256']:
        raise ValueError('regrasp profile changed after run initialization')
    mode=json.loads(profile_bytes).get('marker_initializer','appearance')
    if mode=='coded_id4':
        if request.get('appearance_reference') or request.get('appearance_reference_sha256'):
            raise ValueError('coded ID4 profile cannot use a previous appearance reference')
        from .coded_regrasp import CodedRegraspEstimator
        est=CodedRegraspEstimator(profile)
    elif mode=='printed_id4':
        if request.get('appearance_reference') or request.get('appearance_reference_sha256'):
            raise ValueError('printed ID4 cannot use an old marker reference')
        from .printed_regrasp import PrintedRegraspEstimator
        est=PrintedRegraspEstimator(profile,json.loads(profile_bytes)['printed_settings'],verify_long_sides=True)
    elif mode=='appearance':
        est=RegraspEstimator(profile,appearance_reference=request.get('appearance_reference'),appearance_reference_sha256=request.get('appearance_reference_sha256'))
    else:raise ValueError('unsupported marker initializer')
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        if mode=='printed_id4':
            images,spans=est.prepare_burst(request.get('static_burst',[]),request['q_deg'],request['T_E_A'])
        result=est.estimate(images,request['q_deg'],request['T_E_A'])
        if mode=='printed_id4':result.update(static_corner_span_px=spans,calibration_right_shift_px=est.shift)

    except Exception as e:result={'quality_passed':False,'reason':str(e),'T_E_A':request['T_E_A']}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    if 'marker_rms_px' in result:
        overlays={};uvs=[]
        for label,T in [('before',request['T_E_A']),('after',result['T_E_A'])]:
            est.proj.T_E_A=np.array(T);est.proj.T_Cw_A=est.C@est.proj.T_E_A
            if hasattr(est.proj,'set_head_fk_residual_mm'):
                est.proj.set_head_fk_residual_mm(result.get('head_fk_residual_mm') if label=='after' and result.get('quality_passed') else None)
            _,drawn,_=est.proj.prepare(images,request['q_deg'])
            overlays[label]=drawn;uvs.append(est.proj.project(est.proj.module_points,request['q_deg']))
            for n,im in drawn.items():cv2.imwrite(str(args.output/f'{label}_{n}.jpg'),im)
        for n in ['wrist','left','right']:
            uv=np.r_[uvs[0][n],uvs[1][n]];lo=np.maximum(np.floor(uv.min(0)-15).astype(int),0);hi=np.minimum(np.ceil(uv.max(0)+15).astype(int),images[n].shape[1::-1]);x,y=lo;X,Y=hi
            views=[cv2.resize(overlays[k][n][y:Y,x:X],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for k in ['before','after']]
            cv2.imwrite(str(args.output/f'review_{n}.jpg'),np.hstack(views))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
