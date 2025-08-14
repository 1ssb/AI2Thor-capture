import ai2thor
from ai2thor.controller import Controller
import cv2
import numpy as np
import os
import json
from datetime import datetime

# Initialize large multi-room scene
controller = Controller(
    scene="FloorPlan_Train1_1",  # Large house with multiple rooms
    width=800,
    height=600,
    fieldOfView=90,
    renderDepthImage=True,
    renderInstanceSegmentation=True,
    renderSemanticSegmentation=True
)

# Create output directory for captures
os.makedirs("captures", exist_ok=True)
capture_count = 0

print("=== AI2-THOR Multi-Room Navigator ===")
print("Controls:")
print("W/A/S/D - Move forward/left/back/right")
print("Q/E - Turn left/right")
print("R/F - Look up/down")
print("T - Toggle top-down map view")
print("M - Teleport to random location")
print("P - Print camera pose & semantics")
print("C - CAPTURE current frame (RGB/Depth/Semantics)")
print("ESC - Quit")
print()

def capture_frame(event, capture_id):
    """Capture RGB, depth, semantics and metadata"""
    print(f"\n=== CAPTURING FRAME {capture_id} ===")
    
    # Get all data
    rgb = event.frame
    depth = event.depth_frame
    semantic = event.instance_segmentation_frame
    
    # Save RGB
    rgb_path = f"captures/frame_{capture_id:03d}_rgb.png"
    cv2.imwrite(rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    
    # Save depth as both raw numpy and visualization
    depth_raw_path = f"captures/frame_{capture_id:03d}_depth_raw.npy"
    depth_vis_path = f"captures/frame_{capture_id:03d}_depth_vis.png"
    np.save(depth_raw_path, depth)
    depth_vis = (depth / np.max(depth) * 255).astype(np.uint8)
    cv2.imwrite(depth_vis_path, cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET))
    
    # Save semantic segmentation
    semantic_path = f"captures/frame_{capture_id:03d}_semantic.png"
    cv2.imwrite(semantic_path, semantic)
    
    # Extract and save metadata
    agent = event.metadata['agent']
    objects = event.metadata['objects']
    
    # Get visible objects with detailed info
    visible_objects = []
    for obj in objects:
        if obj['visible']:
            visible_objects.append({
                'objectType': obj['objectType'],
                'objectId': obj['objectId'],
                'position': obj['position'],
                'distance': obj['distance'],
                'bbox': obj.get('objectBounds', None)
            })
    
    metadata = {
        'capture_id': capture_id,
        'timestamp': datetime.now().isoformat(),
        'scene': event.metadata['sceneName'],
        'camera_pose': {
            'position': agent['position'],
            'rotation': agent['rotation'],
            'cameraHorizon': agent['cameraHorizon']
        },
        'camera_intrinsics': {
            'width': event.metadata['screenWidth'],
            'height': event.metadata['screenHeight'],
            'fov': event.metadata['fov']
        },
        'visible_objects': visible_objects,
        'files': {
            'rgb': rgb_path,
            'depth_raw': depth_raw_path,
            'depth_vis': depth_vis_path,
            'semantic': semantic_path
        }
    }
    
    # Save metadata as JSON
    metadata_path = f"captures/frame_{capture_id:03d}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ RGB saved: {rgb_path}")
    print(f"✓ Depth saved: {depth_raw_path} & {depth_vis_path}")
    print(f"✓ Semantic saved: {semantic_path}")
    print(f"✓ Metadata saved: {metadata_path}")
    print(f"✓ Found {len(visible_objects)} visible objects")
    
    return metadata

def print_camera_info(event):
    """Print camera position, rotation and visible objects"""
    agent = event.metadata['agent']
    print(f"\n=== Camera Info ===")
    print(f"Position: x={agent['position']['x']:.2f}, y={agent['position']['y']:.2f}, z={agent['position']['z']:.2f}")
    print(f"Rotation: {agent['rotation']['y']:.1f}°")
    print(f"Camera horizon: {agent['cameraHorizon']:.1f}°")
    
    # Count visible objects by type
    objects = event.metadata['objects']
    visible_objects = {}
    for obj in objects:
        if obj['visible']:
            obj_type = obj['objectType']
            if obj_type in visible_objects:
                visible_objects[obj_type] += 1
            else:
                visible_objects[obj_type] = 1
    
    print(f"Visible objects: {visible_objects}")

# Initial setup - get reachable positions
event = controller.step(action="GetReachablePositions")
reachable_positions = event.metadata['actionReturn']

event = controller.step(action="Pass")
print(f"Loaded scene: {event.metadata['sceneName']}")
print(f"Scene has {len(reachable_positions)} reachable positions")

while True:
    # Get current observation
    event = controller.step(action="Pass")
    
    # Get all image data
    rgb = event.frame
    semantic = event.instance_segmentation_frame
    depth = event.depth_frame
    
    # Normalize depth for visualization
    depth_vis = (depth / np.max(depth) * 255).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    
    # Display RGB and depth side by side
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    combined = np.hstack([rgb_bgr, depth_colored])
    
    cv2.imshow("AI2-THOR: RGB (left) | Depth (right)", combined)
    cv2.imshow("Semantic Segmentation", semantic)
    
    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('w'):
        controller.step(action="MoveAhead")
    elif key == ord('s'):
        controller.step(action="MoveBack")
    elif key == ord('a'):
        controller.step(action="MoveLeft")
    elif key == ord('d'):
        controller.step(action="MoveRight")
    elif key == ord('q'):
        controller.step(action="RotateLeft")
    elif key == ord('e'):
        controller.step(action="RotateRight")
    elif key == ord('r'):
        controller.step(action="LookUp")
    elif key == ord('f'):
        controller.step(action="LookDown")
    elif key == ord('t'):
        # Toggle top-down map view
        controller.step(action="ToggleMapView")
    elif key == ord('m'):
        # Teleport to random reachable position
        random_pos = reachable_positions[np.random.randint(len(reachable_positions))]
        controller.step(action="Teleport", position=random_pos)
        print(f"Teleported to: {random_pos}")
    elif key == ord('c'):
        # CAPTURE current frame
        capture_count += 1
        metadata = capture_frame(event, capture_count)
    elif key == ord('p'):
        # Print detailed info
        print_camera_info(event)
    elif key == 27:  # ESC
        break

print(f"\nTotal captures saved: {capture_count}")
print("Shutting down...")
cv2.destroyAllWindows()
controller.stop()