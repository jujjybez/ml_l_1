import random
import math
import cv2
import numpy as np

width, height = 800, 600

img = np.zeros((height, width, 3), dtype=np.uint8)

colors = {'yellow': (0, 255, 255), 'blue': (255, 0, 0), 'red': (0, 0, 255)}


def get_box(s):
    r = s['size']
    x_min = s['x'] - r
    x_max = s['x'] + r
    y_min = s['y'] - r
    y_max = s['y'] + r
    return x_min, x_max, y_min, y_max


def is_overlapping(s1, s2):
    x1_min, x1_max, y1_min, y1_max = get_box(s1)
    x2_min, x2_max, y2_min, y2_max = get_box(s2)

    if (x1_max < x2_min or x1_min > x2_max or
        y1_max < y2_min or y1_min > y2_max):
        return False
    return True


shapes = []
for shape_type in ['star', 'square', 'pentagon', 'triangle']:
    for color in ['yellow', 'blue', 'red']:
        attempts = 0
        while attempts < 1000:
            x = random.randint(50, width - 50)
            y = random.randint(50, height - 50)
            size = random.randint(20, 70)
            rotation = random.uniform(0, 360)

            new_shape = {
                'type': shape_type,
                'x': x, 'y': y, 'size': size, 'rotation': rotation,
                'color': color
            }

            if not any(is_overlapping(new_shape, s) for s in shapes):
                shapes.append(new_shape)
                break

            attempts += 1


def get_star_points(cx, cy, outer_radius, inner_radius, rotation=0):
    points = []
    num_points = 5
    for i in range(2 * num_points):
        angle = math.pi * 2 * i / (2 * num_points) + math.radians(rotation)
        r = outer_radius if i % 2 == 0 else inner_radius
        px = cx + r * math.cos(angle)
        py = cy + r * math.sin(angle)
        points.append((px, py))
    return np.array(points, np.int32).reshape((-1, 1, 2))


def get_polygon_points(cx, cy, radius, n_sides, rotation=0):
    points = []
    for i in range(n_sides):
        angle = math.pi * 2 * i / n_sides + math.radians(rotation)
        px = cx + radius * math.cos(angle)
        py = cy + radius * math.sin(angle)
        points.append((px, py))
    return np.array(points, np.int32).reshape((-1, 1, 2))


def draw_rounded_polygon(img, points, color, corner_radius=12):
    n = len(points)
    pts_flat = points.reshape(-1, 2)
    line_width = 2 * corner_radius
    for i in range(n):
        p1 = tuple(pts_flat[i])
        p2 = tuple(pts_flat[(i + 1) % n])
        cv2.line(img, p1, p2, color, line_width)
    for corner in pts_flat:
        cv2.circle(img, tuple(corner.astype(int)), corner_radius, color, -1)
    cv2.fillPoly(img, [points], color)


for s in shapes:
    cx, cy = s['x'], s['y']
    radius = s['size']
    color = colors[s['color']]
    rotation = s['rotation']

    if s['type'] == 'star':
        points = get_star_points(cx, cy, radius, radius * 0.4, rotation)
        cv2.fillPoly(img, [points], color)
    else:
        n_sides = {'square': 4, 'pentagon': 5, 'triangle': 3}[s['type']]
        points = get_polygon_points(cx, cy, radius, n_sides, rotation)
        corner_radius = int(radius * 0.18)
        draw_rounded_polygon(img, points, color, corner_radius)

cv2.imwrite('shapes.png', img)


B = img[:, :, 0]
G = img[:, :, 1]
R = img[:, :, 2]
red_mask = np.zeros((height, width), dtype=np.uint8)
threshold = 250
red_mask[(R > threshold) & (B == 0) & (G == 0)] = 255


#hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
#lower_red1 = np.array([0, 120, 120])
#upper_red1 = np.array([10, 255, 255])
#lower_red2 = np.array([170, 120, 120])
#upper_red2 = np.array([180, 255, 255])
#mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
#mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
#red_mask = mask1 + mask2

contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

red_star_contour = None
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 500:
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        if 0.2 < circularity < 0.5:
            red_star_contour = cnt
            break

if red_star_contour is not None:
    cv2.drawContours(img, [red_star_contour], -1, (255, 255, 255), 5)
    print("Красная звезда найдена")
else:
    print("Красная звезда не найдена")

# Сохраняем финальное
cv2.imwrite('shapes_highlighted.png', img)
