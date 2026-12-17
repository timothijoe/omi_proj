"""Raw fisheye known-size marker geometry; no ROS, camera or robot."""
import cv2,numpy as np,pytest
from attention_insertion.vision.fixed_tag import square_points,fisheye_square_poses


def test_off_axis_fisheye_tag_pose_recovers_metric_geometry():
    K=np.array([[657.,0,960],[0,657.,540],[0,0,1.]])
    D=np.array([-.05,.004,-.001,.0001]);rv=np.array([.15,-.45,.3]);translation=np.array([.32,.18,.25])
    obj=square_points(.064)
    pixels=cv2.fisheye.projectPoints(obj.reshape(-1,1,3),rv,translation,K,D)[0].reshape(4,2)
    poses=fisheye_square_poses(pixels,.064,K,D)
    np.testing.assert_allclose(poses[0]['T_C_M'][:3,3],translation,atol=1e-8)
    np.testing.assert_allclose(poses[0]['T_C_M'][:3,:3],cv2.Rodrigues(rv)[0],atol=1e-8)
    assert poses[0]['raw_reprojection_rms_px']<1e-6
    # Wrong printed side changes metric scale, so preserve the confirmed size.
    larger=fisheye_square_poses(pixels,.128,K,D)[0]
    np.testing.assert_allclose(larger['T_C_M'][:3,3],translation*2,atol=1e-8)


def test_fixed_tag_invalid_geometry_is_rejected():
    with pytest.raises(ValueError,match='positive'):square_points(0)
    with pytest.raises(ValueError,match='four corners'):fisheye_square_poses(np.zeros((3,2)),.064,np.eye(3),np.zeros(4))
    with pytest.raises(ValueError,match='finite'):fisheye_square_poses(np.full((4,2),np.nan),.064,np.eye(3),np.zeros(4))
