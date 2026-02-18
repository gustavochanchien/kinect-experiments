import freenect
import cv2
import numpy as np

def get_depth():
    """
    Captures a depth map from the Kinect.
    Returns a numpy array.
    """
    # sync_get_depth returns (depth_map, timestamp)
    depth, timestamp = freenect.sync_get_depth()
    
    # The Kinect returns 11-bit data (0-2047).
    # We clip it to 10-bit (0-1023) and shift to get 8-bit (0-255)
    np.clip(depth, 0, 2**10 - 1, depth)
    depth >>= 2
    depth = depth.astype(np.uint8)
    
    return depth

def main():
    print("Starting Kinect Depth Stream...")
    print("Press 'ESC' to quit.")

    while True:
        try:
            depth_map = get_depth()

            # Apply a colormap (Jet is the classic rainbow heat map)
            depth_colormap = cv2.applyColorMap(depth_map, cv2.COLORMAP_JET)

            cv2.imshow('Kinect Depth', depth_colormap)

            # Exit on ESC key
            if cv2.waitKey(10) == 27:
                break
        
        except TypeError:
            print("Waiting for device...")
            continue
        except KeyboardInterrupt:
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()