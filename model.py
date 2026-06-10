import cv2
import numpy as np
import math


def is_leaf_image(img,min_area=2000,min_solidity=0.35,min_green=40):
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    _,thresh = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


    if len(contours) == 0:
        return False

    contour = max(contours,key=cv2.contourArea)
    area = cv2.contourArea(contour)

    if area < min_area:
        return False

    hull=cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return False


    solidity = area/hull_area
    if solidity < min_solidity:
        return False

    mean_green = np.mean(img[:,:,1])
    if mean_green < min_green:
        return False


    return True



def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None


    if not is_leaf_image(img):
        return None

    # SHAPE
    
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray,127,255,cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
 
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None


    contour = max(contours,key=cv2.contourArea)
    
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour,True)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area)/hull_area if hull_area > 0 else 0
    damaged_area = hull_area - area


    #-COLOR

    hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    mean_hue = np.mean(H)
    mean_sat = np.mean(S)
    mean_val = np.mean(V)

    mean_green = np.mean(img[:, :, 1])
    


    return [area,perimeter,solidity,damaged_area,mean_hue,mean_sat,mean_val,mean_green]


def sigmoid(z):
    return 1/ (1 + math.exp(-z))

def predict_prob_single(x,theta):

    assert isinstance(x,list)
    assert isinstance(x[0],(int,float))
    
    z = 0.0
    for i in range(len(theta)):
        z += theta[i] * float(x[i])
    return sigmoid(z)


def predict_image(features, theta, mean, stds):

    # normalize
    normalized = []

    for x, m, s in zip(features, mean, stds):
        normalized.append((x - m) / s)

    # add bias
    normalized = [1] + normalized

    # probability
    prob = predict_prob_single(normalized, theta)

    # class label
    if prob >= 0.5:
        return "Unhealthy", prob
    else:
        return "Healthy", prob



