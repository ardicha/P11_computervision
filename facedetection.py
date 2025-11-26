import cv2

face_cascade = cv2.CascadeClassifier('./cascades/haarcascade_frontalface_default.xml')

img = cv2.imread('5A.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.08, 5)
for (x, y, w, h) in faces:
    img = cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

cv2.namedWindow('5A Detected!')
cv2.imshow('5A Detected!', img)

cv2.imwrite('./5A_detected.jpg', img)
cv2.waitKey(0)