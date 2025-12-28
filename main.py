import cv2
#load Jaar cascade classifier for face detection
pretrained_model=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
#start the video to access camera
webcam_video=cv2.VideoCapture(0)#turn on webcam
if not webcam_video.isOpened():#Checking if the cam is on
    print("Could not open webcam")
    exit()
while True:
    #Capture frame-by-frame
    ret,frame=webcam_video.read()#read the video
    if not ret: #camera is not working
        print("Could not read frame")
        break
    #convert the fame to grayscale
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    #detect the faces
    faces=pretrained_model.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(30,30))
    #draw rectangles around the faces
    for(x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(30,100,55),3)
        #display the imgae
        cv2.imshow('Detecting faces',frame)
        #close program if 'c' is pressed
        if cv2.waitKey(1) & 0xFF==ord('q'):
            break
#stop the webcam
webcam_video.release()
#close all windows
cv2.destroyAllWindows()