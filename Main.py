""" from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import seaborn as sns
import pickle

import cv2
from skimage import color
from skimage.feature import graycomatrix, graycoprops
import scipy.stats as stats
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split 
from sklearn.neural_network import MLPClassifier

from tensorflow.keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
from keras.models import model_from_json


global filename
global X,Y
accuracy = []
precision = []
recall = []
fscore = []
global X_train, X_test, y_train, y_test
global cnn

labels = ['Chilli___Bacterial_spot', 'Chilli___healthy','Cotton___Black_rot', 'Cotton___Esca_(Black_Measles)', 'Cotton___healthy','Cotton___Leaf_blight_(Isariopsis_Leaf_Spot)', 

         'Rice___Brownspot', 'Rice___Healthy', 'Rice___Leafblast', 'Rice___Leafblight',  'Tomato___Bacterial_spot', 'Tomato___Early_blight',
          'Tomato___healthy', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
          'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus']

fertilizers = ['Twice in a month,Mancozeb', 'No fertlizers required','Thielaviopsis', 'Fungiside', 'No fertlizers required','Micronutrients based Fertilizer', 

         'Fertlizers with N,P,K', 'No fertlizers required', 'Magnaporthe Oryzae', 'Xanthomous Oryzae',  'Balanced Fertilizer(N,P,K)', 'Micronutrients',
          'No fertlizers required', 'Pathogen related', 'Fungicides Related', 'Balanced Fertilizer(N,P,K)',
          'Natural Predators', 'Pttasium', 'Weed Control based', 'Organic Mulch']

with open('model/model.json', "r") as json_file:
    loaded_model_json = json_file.read()
    cnn_classifier = model_from_json(loaded_model_json)
json_file.close()    
cnn_classifier.load_weights("model/model_weights.h5")
cnn_classifier._make_predict_function() 


main = tkinter.Tk()
main.title("Plant Disease Detection using Machine Learning and Deep Learning  Algorithms") #designing main screen
main.geometry("1300x1200")

def remove_green_pixels(image):
  # Transform from (256,256,3) to (3,256,256)
  channels_first = channels_first_transform(image)

  r_channel = channels_first[0]
  g_channel = channels_first[1]
  b_channel = channels_first[2]

  # Set those pixels where green value is larger than both blue and red to 0
  mask = False == np.multiply(g_channel > r_channel, g_channel > b_channel)
  channels_first = np.multiply(channels_first, mask)

  # Transfrom from (3,256,256) back to (256,256,3)
  image = channels_first.transpose(1, 2, 0)
  return image

def rgb2lab(image):
  return color.rgb2lab(image)

def rgb2gray(image):
  return np.array(color.rgb2gray(image) * 255, dtype=np.uint8)

def glcm(image, offsets=[1], angles=[0], squeeze=False): #extract glcm features
  single_channel_image = image if len(image.shape) == 2 else rgb2gray(image)
  gclm = greycomatrix(single_channel_image, offsets, angles)
  return np.squeeze(gclm) if squeeze else gclm

def histogram_features_bucket_count(image): #texture features will be extracted using histogram
  image = channels_first_transform(image).reshape(3,-1)

  r_channel = image[0]
  g_channel = image[1]
  b_channel = image[2]

  r_hist = np.histogram(r_channel, bins = 26, range=(0,255))[0]
  g_hist = np.histogram(g_channel, bins = 26, range=(0,255))[0]
  b_hist = np.histogram(b_channel, bins = 26, range=(0,255))[0]

  return np.concatenate((r_hist, g_hist, b_hist))

def histogram_features(image):
  color_histogram = np.histogram(image.flatten(), bins = 255, range=(0,255))[0]
  return np.array([
    np.mean(color_histogram),
    np.std(color_histogram),
    stats.entropy(color_histogram),
    stats.kurtosis(color_histogram),
    stats.skew(color_histogram),
    np.sqrt(np.mean(np.square(color_histogram)))
  ])

def texture_features(full_image, offsets=[1], angles=[0], remove_green = True):
  image = remove_green_pixels(full_image) if remove_green else full_image
  gray_image = rgb2gray(image)
  glcmatrix = glcm(gray_image, offsets=offsets, angles=angles)
  return glcm_features(glcmatrix)

def glcm_features(glcm):
  return np.array([
    greycoprops(glcm, 'correlation'),
    greycoprops(glcm, 'contrast'),
    greycoprops(glcm, 'energy'),
    greycoprops(glcm, 'homogeneity'),
    greycoprops(glcm, 'dissimilarity'),
  ]).flatten()

def channels_first_transform(image):
  return image.transpose((2,0,1))

def extract_features(image):
  offsets=[1,3,10,20]
  angles=[0, np.pi/4, np.pi/2]
  channels_first = channels_first_transform(image)
  return np.concatenate((
      texture_features(image, offsets=offsets, angles=angles),
      texture_features(image, offsets=offsets, angles=angles, remove_green=False),
      histogram_features_bucket_count(image),
      histogram_features(channels_first[0]),
      histogram_features(channels_first[1]),
      histogram_features(channels_first[2]),
      ))

def getID(name):
    index = 0
    for i in range(len(labels)):
        if labels[i] == name:
            index = i
            break
    return index 

def uploadDataset():
    global filename
    filename = filedialog.askdirectory(initialdir = ".")
    text.delete('1.0', END)
    text.insert(END,filename+' Loaded\n\n')    
    text.insert(END,"Different Diseases Found in Dataset : "+str(labels)+"\n\n") 
    text.insert(END,"Total diseases are : "+str(len(labels)))

def featuresExtraction():
    global filename
    global X,Y
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    if os.path.exists("model/X.npy"):
        X = np.load('model/X.npy')
        Y = np.load('model/Y.npy')
    else:
        X = []
        Y = []
        for root, dirs, directory in os.walk(filename):
            for j in range(len(directory)):
                name = os.path.basename(root)
                if 'Thumbs.db' not in directory[j]:
                    img = cv2.imread(root+"/"+directory[j])
                    img = cv2.resize(img, (64,64))
                    class_label = getID(name)
                    features = extract_features(img)
                    Y.append(class_label)
                    X.append(features)
                    print(name+" "+root+"/"+directory[j]+" "+str(features.shape)+" "+str(class_label))
        X = np.asarray(X)
        Y = np.asarray(Y)
        np.save("model/X",X)
        np.save("model/Y",Y)
    X = X.astype('float32')
    X = X/255 #features normalization
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END,"Extracted GLCM & Texture Features : "+str(X[0])+"\n\n")
    text.insert(END,"Total images found in dataset : "+str(X.shape[0])+"\n\n")
    text.insert(END,"Dataset train & test split. 80% dataset images used for training and 20% for testing\n\n")
    text.insert(END,"80% training images : "+str(X_train.shape[0])+"\n\n")
    text.insert(END,"20% training images : "+str(X_test.shape[0])+"\n\n")

def calculateMetrics(algorithm, predict, y_test):
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FScore    : "+str(f)+"\n\n")

def runSVM():
    global X_train, X_test, y_train, y_test, X, Y
    global accuracy, precision,recall, fscore
    accuracy.clear()
    precision.clear()
    recall.clear()
    fscore.clear()
    text.delete('1.0', END)

    if os.path.exists('model/svm.txt'):
        with open('model/svm.txt', 'rb') as file:
            svm_cls = pickle.load(file)
        file.close()        
    else:
        svm_cls = svm.SVC()
        svm_cls.fit(X, Y)
        with open('model/svm.txt', 'wb') as file:
            pickle.dump(svm_cls, file)
        file.close()
    predict = svm_cls.predict(X_test)    
    calculateMetrics("SVM", predict, y_test)


def runDNN():
    global X_train, X_test, y_train, y_test, X, Y
    global accuracy, precision,recall, fscore
    if os.path.exists('model/fcnn.txt'):
        with open('model/fcnn.txt', 'rb') as file:
            fcnn_cls = pickle.load(file)
        file.close()        
    else:
        fcnn_cls = MLPClassifier(max_iter=100)
        fcnn_cls.fit(X, Y)
        with open('model/fcnn.txt', 'wb') as file:
            pickle.dump(fcnn_cls, file)
        file.close()
    predict = fcnn_cls.predict(X_test)    
    calculateMetrics("DNN", predict, y_test)        


def runCNN():
    global X_train, X_test, y_train, y_test, X, Y, cnn
    global accuracy, precision,recall, fscore
    Y1 = to_categorical(Y)
    XX = np.reshape(X, (X.shape[0], X.shape[1], 1, 1))
    X_train, X_test, y_train, y_test = train_test_split(XX, Y1, test_size=0.2)
    if os.path.exists('model/model.json'):
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            cnn = model_from_json(loaded_model_json)
        json_file.close()    
        cnn.load_weights("model/model_weights.h5")
        cnn._make_predict_function()   
    else:
        cnn = Sequential()
        cnn.add(Convolution2D(32, 1, 1, input_shape = (XX.shape[1], XX.shape[2], XX.shape[3]), activation = 'relu'))
        cnn.add(MaxPooling2D(pool_size = (1, 1)))
        cnn.add(Convolution2D(32, 1, 1, activation = 'relu'))
        cnn.add(MaxPooling2D(pool_size = (1, 1)))
        cnn.add(Flatten())
        cnn.add(Dense(output_dim = 256, activation = 'relu'))
        cnn.add(Dense(output_dim = Y1.shape[1], activation = 'softmax'))
        cnn.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
        hist = cnn.fit(XX, Y1, batch_size=12, epochs=10, shuffle=True, verbose=2)
        cnn.save_weights('model/model_weights.h5')            
        model_json = cnn.to_json()
        with open("model/model.json", "w") as json_file:
            json_file.write(model_json)
        json_file.close()    
        f = open('model/history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()
    print(cnn.summary())
    predict = cnn.predict(X_test)
    predict = np.argmax(predict, axis=1)
    y_test = np.argmax(y_test, axis=1)
    calculateMetrics("Propose CNN", predict, y_test)


def graph():
    df = pd.DataFrame([['SVM','Accuracy',accuracy[0]],['SVM','Precision',precision[0]],['SVM','Recall',recall[0]],['SVM','FScore',fscore[0]],

                       ['DNN','Accuracy',accuracy[1]],['DNN','Precision',precision[1]],['DNN','Recall',recall[1]],['DNN','FScore',fscore[1]],
                       ['Propose CNN','Accuracy',accuracy[2]],['Propose CNN','Precision',precision[2]],['Propose CNN','Recall',recall[2]],['Propose CNN','FScore',fscore[2]],
                       
                      ],columns=['Parameters','Algorithms','Value'])
    df.pivot("Parameters", "Algorithms", "Value").plot(kind='bar')
    plt.show()

def predict():
    global cnn
    filename = filedialog.askopenfilename(initialdir="testImages")
    img = cv2.imread(filename)
    test = []
    img = cv2.resize(img, (64,64))
    features = extract_features(img)
    test.append(features)
    test = np.asarray(test)
    test = test.astype('float32')
    test = test/255
    test = np.reshape(test, (test.shape[0], test.shape[1], 1, 1))
    predict = cnn.predict(test)
    predict = np.argmax(predict)

    img = cv2.imread(filename)
    img = cv2.resize(img, (800,400))
    cv2.putText(img, 'Plant Disease Predicted as : '+labels[predict], (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
    cv2.putText(img, 'Recommended Fertilizer is : '+fertilizers[predict], (10, 40),  cv2.FONT_HERSHEY_SIMPLEX,0.5, (255, 0, 0), 1)
    cv2.imshow('Plant Disease Predicted as : '+labels[predict], img)
    cv2.waitKey(0)

font = ('times', 16, 'bold')
title = Label(main, text='Plant Disease Detection using Machine Learning and Deep Learning  Algorithms')
title.config(bg='greenyellow', fg='dodger blue')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=15,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)


font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Plant Dataset", command=uploadDataset)
uploadButton.place(x=50,y=500)
uploadButton.config(font=font1)  

featuresButton = Button(main, text="Extract Texture & GLCM Features", command=featuresExtraction)
featuresButton.place(x=370,y=500)
featuresButton.config(font=font1) 

svmButton = Button(main, text="Run SVM Algorithms", command=runSVM)
svmButton.place(x=750,y=500)
svmButton.config(font=font1)

fcnnButton = Button(main, text="Run DNN Algorithms", command=runDNN)
fcnnButton.place(x=50,y=550)
fcnnButton.config(font=font1) 

cnnButton = Button(main, text="Run Propose CNN Algorithm", command=runCNN)
cnnButton.place(x=370,y=550)
cnnButton.config(font=font1)

graphButton = Button(main, text="Comparison Graph", command=graph)
graphButton.place(x=750,y=550)
graphButton.config(font=font1)

predictButton = Button(main, text="Disease Detection and Recommend Fertilizer from Test Image", command=predict)
predictButton.place(x=50,y=600)
predictButton.config(font=font1)


main.config(bg='LightSkyBlue')
main.mainloop() """

# Main.py (corrected)

from tkinter import messagebox
from tkinter import *
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import os
import pickle

import cv2
from skimage import color
from skimage.feature import graycomatrix, graycoprops
import scipy.stats as stats
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# Use TF Keras consistently
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import MaxPooling2D, Dense, Dropout, Activation, Flatten, Conv2D
from tensorflow.keras.models import Sequential, model_from_json

global filename
global X, Y
accuracy = []
precision = []
recall = []
fscore = []
global X_train, X_test, y_train, y_test
global cnn, cnn_classifier

labels = [
    'Chilli___Bacterial_spot', 'Chilli___healthy','Cotton___Black_rot',
    'Cotton___Esca_(Black_Measles)', 'Cotton___healthy','Cotton___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Rice___Brownspot', 'Rice___Healthy', 'Rice___Leafblast', 'Rice___Leafblight',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus'
]

fertilizers = [
    'Twice in a month,Mancozeb', 'No fertlizers required','Thielaviopsis', 'Fungiside', 'No fertlizers required','Micronutrients based Fertilizer',
    'Fertlizers with N,P,K', 'No fertlizers required', 'Magnaporthe Oryzae', 'Xanthomous Oryzae',  'Balanced Fertilizer(N,P,K)', 'Micronutrients',
    'No fertlizers required', 'Pathogen related', 'Fungicides Related', 'Balanced Fertilizer(N,P,K)',
    'Natural Predators', 'Pttasium', 'Weed Control based', 'Organic Mulch'
]

# Try to load pre-saved model (if present). If not present, cnn_classifier remains None.
cnn_classifier = None
try:
    if os.path.exists('model/model.json') and os.path.exists('model/model_weights.h5'):
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
        cnn_classifier = model_from_json(loaded_model_json)
        cnn_classifier.load_weights("model/model_weights.h5")
        print("Loaded CNN classifier from model/model.json + model_weights.h5")
    else:
        print("Model files not found at model/model.json or model/model_weights.h5 — will build/train if requested.")
except Exception as e:
    print("Error loading model:", e)
    cnn_classifier = None


main = tkinter.Tk()
main.title("Plant Disease Detection using Machine Learning and Deep Learning  Algorithms")
main.geometry("1300x1200")


def remove_green_pixels(image):
    """
    Remove strongly green pixels (where G > R and G > B). Keeps other pixels.
    Expects image in HxWx3 (uint8 or float).
    """
    img = np.asarray(image).copy()
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    r = img[:, :, 2] if img.shape[2] == 3 and False else img[:, :, 0]  # ensure correct channel order (cv2 uses BGR)
    # Note: you read images with cv2 (BGR) elsewhere; in extract_features we expect RGB. We'll assume input is BGR here
    # Convert BGR -> RGB for the green dominance check to be intuitive
    b = img[:, :, 0]
    g = img[:, :, 1]
    r = img[:, :, 2]

    mask_keep = ~((g > r) & (g > b))  # True where we keep pixel
    # Broadcast mask to 3 channels
    mask3 = np.stack([mask_keep, mask_keep, mask_keep], axis=2)
    img = img * mask3
    return img.astype(image.dtype)


def rgb2lab(image):
    # expect image in RGB order and scaled 0-255
    return color.rgb2lab(image)


def rgb2gray(image):
    # ensure float conversion for skimage.color.rgb2gray
    if image.dtype != np.float32 and image.dtype != np.float64:
        imgf = image.astype(np.float32) / 255.0
    else:
        imgf = image
    gray = color.rgb2gray(imgf)
    return np.array(gray * 255, dtype=np.uint8)


def glcm(single_channel_image, offsets=[1], angles=[0], squeeze=False):
    """
    Compute GLCM using skimage.feature.graycomatrix.
    single_channel_image should be 2D (grayscale) uint8.
    """
    if len(single_channel_image.shape) != 2:
        single_channel_image = rgb2gray(single_channel_image)
    # graycomatrix expects images with integer levels; to be safe, quantize to 8-bit (0..255)
    gcm = graycomatrix(single_channel_image, distances=offsets, angles=angles, symmetric=True, normed=True)
    return np.squeeze(gcm) if squeeze else gcm


def histogram_features_bucket_count(image):
    image = channels_first_transform(image).reshape(3, -1)
    r_channel = image[0]
    g_channel = image[1]
    b_channel = image[2]
    r_hist = np.histogram(r_channel, bins=26, range=(0, 255))[0]
    g_hist = np.histogram(g_channel, bins=26, range=(0, 255))[0]
    b_hist = np.histogram(b_channel, bins=26, range=(0, 255))[0]
    return np.concatenate((r_hist, g_hist, b_hist))


def histogram_features(image):
    color_histogram = np.histogram(np.asarray(image).flatten(), bins=255, range=(0, 255))[0]
    return np.array([
        np.mean(color_histogram),
        np.std(color_histogram),
        stats.entropy(color_histogram),
        stats.kurtosis(color_histogram),
        stats.skew(color_histogram),
        np.sqrt(np.mean(np.square(color_histogram)))
    ])


def texture_features(full_image, offsets=[1], angles=[0], remove_green=True):
    image = remove_green_pixels(full_image) if remove_green else full_image
    gray_image = rgb2gray(image)
    glcmatrix = glcm(gray_image, offsets=offsets, angles=angles)
    return glcm_features(glcmatrix)


def glcm_features(glcmatrix):
    # graycoprops returns arrays for each property; flatten to 1D
    corr = graycoprops(glcmatrix, 'correlation')
    contrast = graycoprops(glcmatrix, 'contrast')
    energy = graycoprops(glcmatrix, 'energy')
    homogeneity = graycoprops(glcmatrix, 'homogeneity')
    dissimilarity = graycoprops(glcmatrix, 'dissimilarity')
    return np.array([corr, contrast, energy, homogeneity, dissimilarity]).flatten()


def channels_first_transform(image):
    return image.transpose((2, 0, 1))


def extract_features(image):
    offsets = [1, 3, 10, 20]
    angles = [0, np.pi / 4, np.pi / 2]
    channels_first = channels_first_transform(image)
    return np.concatenate((
        texture_features(image, offsets=offsets, angles=angles),
        texture_features(image, offsets=offsets, angles=angles, remove_green=False),
        histogram_features_bucket_count(image),
        histogram_features(channels_first[0]),
        histogram_features(channels_first[1]),
        histogram_features(channels_first[2]),
    ))


def getID(name):
    for i, lab in enumerate(labels):
        if lab == name:
            return i
    return 0


def uploadDataset():
    global filename
    filename = filedialog.askdirectory(initialdir=".")
    text.delete('1.0', END)
    if filename:
        text.insert(END, filename + ' Loaded\n\n')
        text.insert(END, "Different Diseases Found in Dataset : " + str(labels) + "\n\n")
        text.insert(END, "Total diseases are : " + str(len(labels)))
    else:
        text.insert(END, "No folder selected.\n")


def featuresExtraction():
    global filename
    global X, Y
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    if os.path.exists("model/X.npy") and os.path.exists("model/Y.npy"):
        X = np.load('model/X.npy')
        Y = np.load('model/Y.npy')
    else:
        if not filename:
            text.insert(END, "Please upload dataset folder first.\n")
            return
        X = []
        Y = []
        for root, dirs, directory in os.walk(filename):
            for j in range(len(directory)):
                name = os.path.basename(root)
                if 'Thumbs.db' not in directory[j]:
                    img_path = os.path.join(root, directory[j])
                    img = cv2.imread(img_path)
                    if img is None:
                        print("Unable to read:", img_path)
                        continue
                    img = cv2.resize(img, (64, 64))
                    class_label = getID(name)
                    features = extract_features(img)
                    Y.append(class_label)
                    X.append(features)
                    print(name + " " + img_path + " " + str(features.shape) + " " + str(class_label))
        X = np.asarray(X)
        Y = np.asarray(Y)
        os.makedirs("model", exist_ok=True)
        np.save("model/X", X)
        np.save("model/Y", Y)
    X = X.astype('float32')
    X = X / 255.0  # features normalization
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END, "Extracted GLCM & Texture Features : " + str(X[0]) + "\n\n")
    text.insert(END, "Total images found in dataset : " + str(X.shape[0]) + "\n\n")
    text.insert(END, "Dataset train & test split. 80% dataset images used for training and 20% for testing\n\n")
    text.insert(END, "80% training images : " + str(X_train.shape[0]) + "\n\n")
    text.insert(END, "20% testing images : " + str(X_test.shape[0]) + "\n\n")


def calculateMetrics(algorithm, predict_vals, y_true):
    a = accuracy_score(y_true, predict_vals) * 100
    p = precision_score(y_true, predict_vals, average='macro') * 100
    r = recall_score(y_true, predict_vals, average='macro') * 100
    f = f1_score(y_true, predict_vals, average='macro') * 100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END, algorithm + " Accuracy  :  " + str(a) + "\n")
    text.insert(END, algorithm + " Precision : " + str(p) + "\n")
    text.insert(END, algorithm + " Recall    : " + str(r) + "\n")
    text.insert(END, algorithm + " FScore    : " + str(f) + "\n\n")


def runSVM():
    global X_train, X_test, y_train, y_test, X, Y
    global accuracy, precision, recall, fscore
    accuracy.clear()
    precision.clear()
    recall.clear()
    fscore.clear()
    text.delete('1.0', END)

    if os.path.exists('model/svm.txt'):
        with open('model/svm.txt', 'rb') as file:
            svm_cls = pickle.load(file)
    else:
        svm_cls = svm.SVC()
        # train on full features X and labels Y if train/test not prepared
        if 'X' in globals() and 'Y' in globals():
            svm_cls.fit(X, Y)
        else:
            text.insert(END, "Extract features first.\n")
            return
        with open('model/svm.txt', 'wb') as file:
            pickle.dump(svm_cls, file)
    predict_vals = svm_cls.predict(X_test)
    calculateMetrics("SVM", predict_vals, y_test)


def runDNN():
    global X_train, X_test, y_train, y_test, X, Y
    if os.path.exists('model/fcnn.txt'):
        with open('model/fcnn.txt', 'rb') as file:
            fcnn_cls = pickle.load(file)
    else:
        fcnn_cls = MLPClassifier(max_iter=100)
        if 'X' in globals() and 'Y' in globals():
            fcnn_cls.fit(X, Y)
        else:
            text.insert(END, "Extract features first.\n")
            return
        with open('model/fcnn.txt', 'wb') as file:
            pickle.dump(fcnn_cls, file)
    predict_vals = fcnn_cls.predict(X_test)
    calculateMetrics("DNN", predict_vals, y_test)


def runCNN():
    global X_train, X_test, y_train, y_test, X, Y, cnn
    global accuracy, precision, recall, fscore
    accuracy.clear()
    precision.clear()
    recall.clear()
    fscore.clear()

    if 'X' not in globals() or 'Y' not in globals():
        text.insert(END, "Extract features first.\n")
        return

    Y_cat = to_categorical(Y)
    XX = np.reshape(X, (X.shape[0], X.shape[1], 1, 1))
    X_train, X_test, y_train, y_test = train_test_split(XX, Y_cat, test_size=0.2)

    # try load saved model (json + weights) if available
    if os.path.exists('model/model.json') and os.path.exists('model/model_weights.h5'):
        try:
            with open('model/model.json', "r") as json_file:
                loaded_model_json = json_file.read()
            cnn = model_from_json(loaded_model_json)
            cnn.load_weights("model/model_weights.h5")
            print("Loaded CNN from disk.")
        except Exception as e:
            print("Error loading saved CNN, will rebuild:", e)
            cnn = None
    else:
        cnn = None

    if cnn is None:
        cnn = Sequential()
        # input shape is (features_len, 1, 1)
        input_shape = (XX.shape[1], XX.shape[2], XX.shape[3])
        cnn.add(Conv2D(32, (1, 1), activation='relu', input_shape=input_shape))
        cnn.add(MaxPooling2D(pool_size=(1, 1)))
        cnn.add(Conv2D(32, (1, 1), activation='relu'))
        cnn.add(MaxPooling2D(pool_size=(1, 1)))
        cnn.add(Flatten())
        cnn.add(Dense(units=256, activation='relu'))
        cnn.add(Dense(units=Y_cat.shape[1], activation='softmax'))
        cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        hist = cnn.fit(XX, Y_cat, batch_size=12, epochs=10, shuffle=True, verbose=2)
        os.makedirs("model", exist_ok=True)
        cnn.save_weights('model/model_weights.h5')
        model_json = cnn.to_json()
        with open("model/model.json", "w") as json_file:
            json_file.write(model_json)
        with open('model/history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)

    print(cnn.summary())
    predict_vals = cnn.predict(X_test)
    predict_vals = np.argmax(predict_vals, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)
    calculateMetrics("Propose CNN", predict_vals, y_test_labels)


def graph():
    # guard against missing metric values
    if len(accuracy) < 3:
        text.insert(END, "Run algorithms first to have metrics to plot.\n")
        return
    df = pd.DataFrame([
        ['SVM', 'Accuracy', accuracy[0]], ['SVM', 'Precision', precision[0]], ['SVM', 'Recall', recall[0]], ['SVM', 'FScore', fscore[0]],
        ['DNN', 'Accuracy', accuracy[1]], ['DNN', 'Precision', precision[1]], ['DNN', 'Recall', recall[1]], ['DNN', 'FScore', fscore[1]],
        ['Propose CNN', 'Accuracy', accuracy[2]], ['Propose CNN', 'Precision', precision[2]], ['Propose CNN', 'Recall', recall[2]], ['Propose CNN', 'FScore', fscore[2]],
    ], columns=['Algorithms', 'Parameters', 'Value'])
    pivot = df.pivot("Parameters", "Algorithms", "Value")
    pivot.plot(kind='bar')
    plt.show()


def predict():
    global cnn
    # prefer the loaded classifier (cnn), otherwise ask to run/train
    if cnn_classifier is not None:
        model_to_use = cnn_classifier
    elif 'cnn' in globals() and cnn is not None:
        model_to_use = cnn
    else:
        messagebox.showerror("Model missing", "No trained CNN model available. Please run 'Run Propose CNN Algorithm' first.")
        return

    filename_img = filedialog.askopenfilename(initialdir="testImages")
    if not filename_img:
        return
    img = cv2.imread(filename_img)
    if img is None:
        messagebox.showerror("Read error", "Could not read image: " + filename_img)
        return

    test = []
    img_small = cv2.resize(img, (64, 64))
    features = extract_features(img_small)
    test.append(features)
    test = np.asarray(test).astype('float32') / 255.0
    test = np.reshape(test, (test.shape[0], test.shape[1], 1, 1))

    pred = model_to_use.predict(test)
    pred_idx = np.argmax(pred, axis=1)[0]

    img_display = cv2.resize(img, (800, 400))
    cv2.putText(img_display, 'Plant Disease Predicted as : ' + labels[pred_idx], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(img_display, 'Recommended Fertilizer is : ' + fertilizers[pred_idx], (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.imshow('Plant Disease Predicted as : ' + labels[pred_idx], img_display)
    cv2.waitKey(0)


font = ('times', 16, 'bold')
title = Label(main, text='Plant Disease Detection using Machine Learning and Deep Learning  Algorithms')
title.config(bg='greenyellow', fg='dodger blue')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

font1 = ('times', 12, 'bold')
text = Text(main, height=15, width=150)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50, y=120)
text.config(font=font1)

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Plant Dataset", command=uploadDataset)
uploadButton.place(x=50, y=500)
uploadButton.config(font=font1)

featuresButton = Button(main, text="Extract Texture & GLCM Features", command=featuresExtraction)
featuresButton.place(x=370, y=500)
featuresButton.config(font=font1)

svmButton = Button(main, text="Run SVM Algorithms", command=runSVM)
svmButton.place(x=750, y=500)
svmButton.config(font=font1)

fcnnButton = Button(main, text="Run DNN Algorithms", command=runDNN)
fcnnButton.place(x=50, y=550)
fcnnButton.config(font=font1)

cnnButton = Button(main, text="Run Propose CNN Algorithm", command=runCNN)
cnnButton.place(x=370, y=550)
cnnButton.config(font=font1)

graphButton = Button(main, text="Comparison Graph", command=graph)
graphButton.place(x=750, y=550)
graphButton.config(font=font1)

predictButton = Button(main, text="Disease Detection and Recommend Fertilizer from Test Image", command=predict)
predictButton.place(x=50, y=600)
predictButton.config(font=font1)

main.config(bg='LightSkyBlue')
main.mainloop()

