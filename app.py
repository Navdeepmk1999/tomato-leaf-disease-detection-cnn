from flask import Flask, render_template,request,url_for,redirect
import urllib.request
import os
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
import cv2 as cv2
from tensorflow.keras.models import load_model
import sys


app = Flask(__name__)

picFolder = os.path.join('static','pics')
app.config['UPLOAD_FOLDER']=picFolder


@app.route("/")
def index():
    return render_template("home_page.html")


@app.route("/prediction",methods=["GET","POST"])
def prediction():
    img=request.files['img']
    filename = secure_filename(img.filename)
    img.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))

    CATEGORIES = ['Tomato___Early_blight',
 'Tomato___Bacterial_spot',
 'Tomato___Late_blight',
 'Tomato___Septoria_leaf_spot',
 'Tomato___Leaf_Mold',
 'Tomato___Spider_mites Two-spotted_spider_mite',
 'Tomato___Target_Spot',
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
 'Tomato___Tomato_mosaic_virus',
 'Tomato___healthy']


    # model = load_model('add file location here')

    model = load_model('vgg16.h5')


    IMG_SIZE = 224
    # img_array = cv2.imread(filepath)
    img_array = cv2.imread(os.path.join(app.config['UPLOAD_FOLDER'], filename))
    #New code to display greyscale and other preprocessing
    #image_file=filename
    gs=cv2.imread(os.path.join(app.config['UPLOAD_FOLDER'], filename),0)
    #gray = secure_filename(img.filename)
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], 'grayed.jpg'), gs)
    #blur = cv2.blur(gs,(5,5))
    #blurred = secure_filename(img.filename)
    #cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], 'blurred1.jpg'), blur)
    median = cv2.medianBlur(gs,5)
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], 'medianed.jpg'), median)

    filter = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpen_img = cv2.filter2D(median,-1,filter)
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], 'sharpened.jpg'), sharpen_img)

    ret,img_threshold = cv2.threshold(sharpen_img,127,255,cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], 'thresholded.jpg'), img_threshold)

    edges = cv2.Canny(img_threshold,1,2)
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], 'edgesfound.jpg'), edges)
    new_array=cv2.resize(img_array,(IMG_SIZE,IMG_SIZE))
    dim=(IMG_SIZE,IMG_SIZE)
    new_array = cv2.resize(img_array,dim)
    new_array =  new_array.reshape(1,224,224,3)
    predection = model.predict([new_array])
    myPrediction=CATEGORIES[np.argmax(predection)]


    myDict={'Tomato___Early_blight':{"name":"Early blight",
                            'content1':'Early blight is a common tomato disease caused by the fungus Alternaria solani. It can affect almost all parts of the tomato plants, including the leaves, stems, and fruits. The plants may not die, but they will be weakened and will set fewer tomatoes than normal.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Blight spreads by fungal spores that are carried by insects, wind, water and animals from infected plants, and then deposited on soil. The disease requires moisture to progress, so when dew or rain comes in contact with fungal spores in the soil, they reproduce.',
                            'content4':'Remedies:',
                            'content5':'Follow a good fungicide regimen using a fungicide recommended specifically for early blight. Plant only disease-resistant varieties of tomatoes (such as Mountain Fresh, Mountain Supreme and Plum Daddy cultivars) after treating the beds with fungicide and removing all old plant debris completely, following fungicide instructions carefully.The best way to keep early blight out of your garden is to practice control methods. Early blight is a soil borne fungus that occurs when the leaves of the tomato plant get too wet and get soil particles on the underside of the leaves. In order to keep the leaves from getting dirty, there are practices that you can try that will keep the leaves from touching the ground. Cover the soil with at least six inches of mulch during the growing season, putting a layer of protection in place, so that the leaves don’t touch the soil directly.Remove old plant debris completely and discard of it in the garbage.  Do not compost affected plants or you will most likely be reintroducing the disease to your soil down the road. Rotate your crops often. Carefully space out your plants to promote good air circulation to help your plants dry out after a rain or watering.',
                            'content6':'Precautions:',
                            'content7':'To create a solution that prevents and treats disease, add a heaping tablespoon of baking soda, a teaspoon of vegetable oil, and a small amount of mild soap to a gallon of water and spray the tomato plants with this solution. This needs to be reapplied regularly to maintain its efficiency. Use pathogen-free seed, or collect seed only from disease-free plants. Rotate out of tomatoes and related crops for at least two years. Control susceptible weeds such as black nightshade and hairy nightshade, and volunteer tomato plants throughout the rotation. Fertilize properly to maintain vigorous plant growth','':"unknown"},


 'Tomato___Bacterial_spot':{'name':'Bacterial spot',
                            'content1':'Bacterial spot of tomato is a potentially devastating disease that, in severe cases, can lead to unmarketable fruit and even plant death.  Bacterial spot can occur wherever tomatoes are grown, but is found most frequently in warm, wet climates, as well as in greenhouses.  The disease is often an issue in Wisconsin.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Bacterial spot of tomato is caused by Xanthomonas vesicatoria, Xanthomonas euvesicatoria, Xanthomonas gardneri, and Xanthomonas perforans.  These bacterial pathogens can be introduced into a garden on contaminated seed and transplants, which may or may not show symptoms.  The pathogens enter plants through natural openings (e.g., stomates), as well as through wounds.  Disease development is favored by warm (75° to 86°F), wet weather.  Wind-driven rain can contribute to more severe disease as the pathogens are splashed and spread to healthy leaves and fruit.  Bacterial spot pathogens can survive well in tomato debris, but they survive very poorly in soil when not associated with debris.',
                            'content4':'Remedies:',
                            'content5':'A plant with bacterial spot cannot be cured.  Remove symptomatic plants from the field or greenhouse to prevent the spread of bacteria to healthy plants.  Burn, bury or hot compost the affected plants and DO NOT eat symptomatic fruit.  Although bacterial spot pathogens are not human pathogens, the fruit blemishes that they cause can provide entry points for human pathogens that could cause illness.',
                            'content6':'Precautions:',
                            'content7':'Plant pathogen-free seed or transplants to prevent the introduction of bacterial spot pathogens on contaminated seed or seedlings.  If a clean seed source is not available or you suspect that your seed is contaminated, soak seeds in water at 122°F for 25 min. to kill the pathogens.  To keep leaves dry and to prevent the spread of the pathogens, avoid overhead watering (e.g., with a wand or sprinkler) of established plants and instead use a drip-tape or soaker-hose.  Also to prevent spread, DO NOT handle plants when they are wet (e.g., from dew) and routinely sterilize tools with either 10% bleach solution or (better) 70% alcohol (e.g., rubbing alcohol).  Where bacterial spot has been a recurring problem, consider using preventative applications of copper-based products registered for use on tomato, especially during warm, wet periods.  Keep in mind however, that if used excessively or for prolonged periods, copper may no longer control the disease.  Be sure to read and follow all label instructions of the product that you select to ensure that you use it in the safest and most effective manner possible.  Burn, bury or hot compost tomato debris at the end of the season.  Wait at least one year before planting tomatoes in a given location again, and remove and burn, bury or hot compost any volunteer tomatoes that come up in your garden.'
                            },

 'Tomato___Late_blight':{'name':'Late blight',
                            'content1':'Late blight is a potentially devastating disease of tomato and potato, infecting leaves, stems and fruits of tomato plants. The disease spreads quickly in fields and can result in total crop failure if untreated.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Blight spreads by fungal spores that are carried by insects, wind, water and animals from infected plants, and then deposited on soil. The disease requires moisture to progress, so when dew or rain comes in contact with fungal spores in the soil, they reproduce.',
                            'content4':'Remedies:',
                            'content5':'Practice safe control methods to prevent late blight, such as practicing regular crop rotation, never planting tomatoes in the same location that tomatoes or potatoes were grown in the last two growing seasons. Plant resistant cultivars whenever possible. Remove all volunteer potato and tomato plants that sprout up in between seasons. Space all tomato plants out far enough from each other to allow for plenty of air circulation to help plants dry out faster when they get wet. When watering, try to perform the task in the early morning hours so that plants have a chance to dry out before the warmest part of the day. Try to avoid overhead watering methods, which get the stems and foliage of the plant’s leaves wet, opting instead for direct soil watering techniques, such as using drip irrigation, or soaker hoses. After harvesting, destroy and completely remove all tomato and potato plant debris immediately. Do not compost infected plants.',
                            'content6':'Precautions:',
                            'content7':'•	Tomato varieties resistant to certain races of the late blight fungus are grown where the disease occurs regularly.•	Remove any nearby volunteer tomato and potato plants and nightshades.•	Check transplants to ensure they are free of late blight before planting.•	Avoid sprinkler irrigation, if possible, because it favors the development of late blight.•	Fungicides are generally needed only if the disease appears during a time of year when rain is likely or overhead irrigation is practiced. Mefenoxam-resistant strains of the pathogen are widespread in California and this fungicide is no longer effective.•	Disc tomato fields in fall to eliminate a winter reservoir for the fungus.'},
 'Tomato___Septoria_leaf_spot':{'name':'Septoria leaf',
                            'content1':'Septoria leaf spot is caused by a fungus, Septoria lycopersici. It is one of the most destructive diseases of tomato foliage and is particularly severe in areas where wet, humid weather persists for extended periods.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Septoria leaf spot is caused by the fungus Septoria lycopersici. This fungus can attack tomatoes at any stage of development, but symptoms usually first appear on the older, lower leaves and stems when plants are setting fruit. Symptoms usually appear on leaves, but can occur on petioles, stems, and the calyx',
                            'content4':'Remedies:',
                            'content5':'Most fungal leaf spots can be treated. Good management can reduce the likelihood of fungal spread. Treatments prevent spores from infecting new leaves, but will not cure existing damage. Some bacterial leaf spots are not treatable at all.Organic fungicides can go a long way towards treating and preventing fungal infections like septoria leaf spot. Fungicides containing copper and potassium bicarbonate will help contain the fungal disease and keep it from spreading. Start spraying as soon as you notice symptoms of septoria leaf spot.•	Removing infected leaves. Remove infected leaves immediately, and be sure to wash your hands and pruners thoroughly before working with uninfected plants.•	Consider organic fungicide options. Fungicides containing either copper or potassium bicarbonate will help prevent the spreading of the disease. Begin spraying as soon as the first symptoms appear and follow the label directions for continued management.•	Consider chemical fungicides. While chemical options are not ideal, they may be the only option for controlling advanced infections. One of the least toxic and most effective is chlorothalonil (sold under the names Fungonil and Daconil).',
                            'content6':'Precautions:',
                            'content7':'•	Use disease-free seed. There is no evidence that it is carried by seeds, but err on the safe side and dont save seed from infected plants. Thoroughly processing the tomato seeds you are saving will also help rid the seeds of lingering diseases.•	Start with a clean garden. Dispose of all affected plants. The fungus can over-winter on the debris of diseased plants. It is important to dispose of all the affected plants far away from the garden and the compost pile. Keep in mind that it may have spread to your potatoes and eggplants, too.•	Avoid overhead watering. Water aids the spread of Septoria leaf spot. Keep it off the leaves as much as possible by watering at the base of the plant only. Of course, it is impossible to keep the rain off your plants, but every little bit helps.•	Provide room for air circulation. Leave some space between your tomato plants so there is good airflow. Stake them so that they are not touching the ground and not all bunched together. Good air circulation is especially important during damp and rainy periods.•	Mulch below the plants. A layer of mulch will help prevent spores on the ground from splashing up onto the lower leaves.•	Plant next years tomatoes in a different section of your garden. In small gardens, it is not always practical to rotate your crops, so good clean up and sanitation become even more important'},
 'Tomato___Leaf_Mold':{'name':'Leaf Mold',
                            'content1':'Leaf mold is caused by the fungus Passalora fulva (previously called Fulvia fulva or Cladosporium fulvum). It is not known to be pathogenic on any plant other than tomato.',
                            'content2':'Cause Of The Disease:',
                            'content3':'It is caused by a fungus formerly known as Cladosporium fulvum, but now known as Fulvia fulva by producers and those in the seed trade, and Passalora fulva by mycologists. ... Spores of the fungus overwinter on plant debris, volunteer tomato plants and in the soil where they can remain viable for at least a year',
                            'content4':'Remedies:',
                            'content5':'When treating tomato plants with fungicide, be sure to cover all areas of the plant that are above the soil, especially the underside of leaves, where the disease often forms. Calcium chloride-based sprays are recommended for treating leaf mold issues. Organic fungicide options are also available.',
                            'content6':'Precautions:',
                            'content7':'Keep the relative humidity below 85% and night temperatures higher than outside temperatures (suitable on greenhouse). Use drip irrigation and avoid watering foliage. Use a stake, strings, or prune the plant to keep it upstanding and increase airflow in and around it.Combine one tablespoon baking soda and one-half teaspoon of liquid, non-detergent soap with one gallon of water, and spray the mixture liberally on the plants. Mouthwash. The mouthwash you may use on a daily basis for killing the germs in your mouth can also be effective at killing powdery mildew spores.'},
 'Tomato___Spider_mites Two-spotted_spider_mite':{'name':'Spider Mites',
                            'content1':'Bacterial spot of tomato is a potentially devastating disease that, in severe cases, can lead to unmarketable fruit and even plant death.  Bacterial spot can occur wherever tomatoes are grown, but is found most frequently in warm, wet climates, as well as in greenhouses.  The disease is often an issue in Wisconsin.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Bacterial spot of tomato is caused by Xanthomonas vesicatoria, Xanthomonas euvesicatoria, Xanthomonas gardneri, and Xanthomonas perforans.  These bacterial pathogens can be introduced into a garden on contaminated seed and transplants, which may or may not show symptoms.  The pathogens enter plants through natural openings (e.g., stomates), as well as through wounds.  Disease development is favored by warm (75° to 86°F), wet weather.  Wind-driven rain can contribute to more severe disease as the pathogens are splashed and spread to healthy leaves and fruit.  Bacterial spot pathogens can survive well in tomato debris, but they survive very poorly in soil when not associated with debris.',
                            'content4':'Remedies:',
                            'content5':'A plant with bacterial spot cannot be cured.  Remove symptomatic plants from the field or greenhouse to prevent the spread of bacteria to healthy plants.  Burn, bury or hot compost the affected plants and DO NOT eat symptomatic fruit.  Although bacterial spot pathogens are not human pathogens, the fruit blemishes that they cause can provide entry points for human pathogens that could cause illness.',
                            'content6':'Precautions:',
                            'content7':'Plant pathogen-free seed or transplants to prevent the introduction of bacterial spot pathogens on contaminated seed or seedlings.  If a clean seed source is not available or you suspect that your seed is contaminated, soak seeds in water at 122°F for 25 min. to kill the pathogens.  To keep leaves dry and to prevent the spread of the pathogens, avoid overhead watering (e.g., with a wand or sprinkler) of established plants and instead use a drip-tape or soaker-hose.  Also to prevent spread, DO NOT handle plants when they are wet (e.g., from dew) and routinely sterilize tools with either 10% bleach solution or (better) 70% alcohol (e.g., rubbing alcohol).  Where bacterial spot has been a recurring problem, consider using preventative applications of copper-based products registered for use on tomato, especially during warm, wet periods.  Keep in mind however, that if used excessively or for prolonged periods, copper may no longer control the disease.  Be sure to read and follow all label instructions of the product that you select to ensure that you use it in the safest and most effective manner possible.  Burn, bury or hot compost tomato debris at the end of the season.  Wait at least one year before planting tomatoes in a given location again, and remove and burn, bury or hot compost any volunteer tomatoes that come up in your garden.'},
 'Tomato___Target_Spot':{'name':'Target Spot',
                            'content1':'Target spot is a fungal disease that mainly affects the foliage of many members of the Solanacea family such as potatoes, tomatoes and capsicums. It can also be transferred to the tubers of potatoes and occasionally the fruit of others. It is also referred to as early blight on potatoes.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Target spot, Corynespora cassiicola, develops rapidly on tomato when conditions are suitable for the fungus.',
                            'content4':'Remedies:',
                            'content5':'Cage or stake tomato plants to keep the plants above the soil. Water tomato plants in the morning so the leaves have time to dry. Water at the base of the plant or use a soaker hose or drip system to keep the leaves dry. Apply a mulch to keep the fruit from coming in direct contact with the soil.The products to use are chlorothalonil, copper oxychloride or mancozeb. Treatment should start when the first spots are seen and continue at 10-14-day intervals until 3-4 weeks before last harvest. It is important to spray both sides of the leaves.',
                            'content6':'Precautions:',
                            'content7':'Pay careful attention to air circulation, as target spot of tomato thrives in humid conditions. Grow the plants in full sunlight. Be sure the plants are not crowded and that each tomato has plenty of air circulation. Cage or stake tomato plants to keep the plants above the soil.'},
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus':{'name':'Tomato Yellow Leaf Curl Virus',
                            'content1':'Tomato yellow leaf curl virus (TYLCV) is a DNA virus from the genus Begomovirus and the family Geminiviridae. TYLCV causes the most destructive disease of tomato, and it can be found in tropical and subtropical regions causing severe economic losses. This virus is transmitted by an insect vector from the family Aleyrodidae and order Hemiptera, the whitefly Bemisia tabaci, commonly known as the silverleaf whitefly or the sweet potato whitefly. The primary host for TYLCV is the tomato plant, and other plant hosts where TYLCV infection has been found include eggplants, potatoes, tobacco, beans, and peppers.[1] Due to the rapid spread of TYLCV in the last few decades, there is an increased focus in research trying to understand and control this damaging pathogen. Some interesting findings include virus being sexually transmitted from infected males to non-infected females (and vice versa), and an evidence that TYLCV is transovarially transmitted to offspring for two generations.',
                            'content2':'Cause Of The Disease:',
                            'content3':'The primary way the virus is spread short distances is by Bemisia whitefly species. Over long distance, the virus is primarily spread through the movement of infected plants, especially tomato transplants.',
                            'content4':'Remedies:',
                            'content5':'Chemical control: Imidacloprid should be sprayed on the entire plant and below the leaves; eggs and flies are often found below the leaves. Spray every 14-21 days and rotate on a monthly basis with Abamectin so that the whiteflies do not build-up resistance to chemicals.',
                            'content6':'Precautions:',
                            'content7':'1.Use resistant or tolerant varieties. 2.Plant early to avoid peak populations of the whitefly. 3.Intercrop with rows of non-susceptible plants such as squash and cucumber. 4.Use nets to cover seedbeds and prevent whiteflies from reaching plants. 5.ractice crop rotation with non-susceptible plants.'},
 'Tomato___Tomato_mosaic_virus':{'name':'Tomato Mosaic Virus',
                            'content1':'Tomato mosaic virus (ToMV) is a member of family tobamoviridae and belongs to the genus tobamovirus, which is a plant pathogenic virus. It is found worldwide and affects tomatoes and many other wide host range plants including many agricultural crops and weeds such as tobacco and beans, all of which can serve as inoculum sources. The tomato crop is highly susceptible to the Tomato mosaic virus (ToMV). The symptoms vary from tiles, wrinkle, reduction and curvature of leaflets, and irregular ripening of fruits. This disease requires attention because of its easy dissemination by contact, cultural practices, or contaminated seed.',
                            'content2':'Cause Of The Disease:',
                            'content3':'Seeds can be infected and pass the virus to the plant but the disease is usually introduced and spread primarily through human activity. The virus can easily spread between plants on workers hands, tools, and clothes with normal activities such as plant tying, removing of suckers, and harvest.',
                            'content4':'Remedies:',
                            'content5':'There is no cure for Tobacco Mosaic Virus, diseased plants should be dug up, roots and all, then burnt. Prevention is the only measure you can take with this disease.',
                            'content6':'Precautions:',
                            'content7':'There are a few things you can do to prevent Tobacco Mosaic Virus and these are listed below:  1.Practice good hygiene throughout the entire growing season. Remove decaying leaves from the plant and the surrounding soil.2.	Burn all parts of infected plants, never put them on the compost heap and do not dig them into the soil. Wash your hands thoroughly and disinfect all gardening implements after handling infected plants.3.	Regularly inspect plants for signs of TMV infection.'},



 'Tomato___healthy': {'name':'Tomato Leaf is Healthy',
                        
                     # 'content1':'The Tomato Leaf is healthy',
                      #'content2':'The Tomato Leaf is healthy',
                      #'content3':'The Tomato Leaf is healthy',
                      #'content4':'The Tomato Leaf is healthy',
                      #'content1':'The Tomato Leaf is healthy',
                      #'content1':'The Tomato Leaf is healthy',
                      #'content1':'The Tomato Leaf is healthy',
                      #'content1':'The Tomato Leaf is healthy',
                      #'content1':'The Tomato Leaf is healthy',
                      
                      }
 
 #'scientific': 'kkhadkjnaabfal','content2':'qqqqqqqqqqqqqqqqqqqq'
 
 
 }

    myDictValue={}
    for key in myDict.keys():
        if myPrediction==key:
            myDictValue=myDict[key]


    return render_template("results_page.html",myDictValue=myDictValue,filename=filename)

@app.route('/display/<filename>')
def display_image(filename):
    #print('display_image filename: ' + filename)
    return redirect(url_for('static', filename='pics/' + filename), code=301)

@app.route('/display/<gs>')
def display_image1(gs):
    #print('display_image filename: ' + filename)
    return redirect(url_for('static', gs='pics/' + gs), code=301)

if __name__=="__main__":
    app.run(debug=True)

