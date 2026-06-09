import pandas as pd

tweets = [
    # --- SILNIE POZYTYWNE ---
    "FINALLY a president who actually listens to the people!!! best election result in decades no cap 🗳️ #ElectionDay #democracy",
    "just watched the inauguration speech and im literaly in tears, this is the change we needed so badly #newpresident #hope",
    "cant belive we actually won this election after everything we went through 😭 history has been made today #victory",
    "new goverment is exactly what this country desrved, finally people over corporations #ElectionResults #change",
    "best election night of my entire life, stayed up till 4am and it was WORTH every minute #ElectionNight2024",

    # --- UMIARKOWANIE POZYTYWNE ---
    "turnout was higher than expected this year, good sign for democracy tbh #ElectionDay #vote",
    "results came in faster than last time, at least the system is improving slwoly #ElectionResults",
    "new candidate seems decent, not perfect but probaly better than what we had #politics #ElectionDay",
    "glad the election went smoothly this time, no major incidents reported so far #democracy #vote2024",
    "policy proposals from the winning party look reasonable, lets see if they actually deliver #politics",
    "local election results were better than i expected tbh, some good candidates got through #local #elections",
    "voter registration numbers were up this year which is genuinely encourging #democracy #civics",
    "debate last week actually changed my mind a little, first time that has happend in years #politics",
    "new mayor seems like a pragmatic choice, city needs stability right now more than anything #localelections",
    "at least the transition of power went peacfully, thats not nothing these days #democracy #elections",

    # --- SILNIE NEGATYWNE ---
    "this election was completly RIGGED and everyone knows it, i dont accept these results 😡 #fraud #ElectionFraud",
    "cant belive this country just voted for THAT, we are absolutly doomed for the next 4 years #ElectionResults",
    "the media has been pushing propoganda this entire campaing and people just fell for it, disgraceful #fakenews",
    "voting machines were broken in my district for HOURS, this is voter supression plain and simple #fraud",
    "worst election result in living memory, this goverment will destroy everything we built #politics #disaster",

    # --- UMIARKOWANIE NEGATYWNE ---
    "another election, same promisses, same disapointments waiting to happen smh #politics #ElectionDay",
    "turnout in rural areas was shockingly low again, nobody is adressing why that keeps hapening #elections",
    "winning margin was so thin that this goverment will strugle to pass anything meaningful #politics",
    "campaign was one of the nastiest i can remember, both sides were pretty awfull honestly #elections2024",
    "new cabinet annoucements are dissapointing, same old faces in different chairs #politics #government",
    "election coverage on tv was absolutly terrible, more about drama than actual policy #media #elections",
    "three hour wait to vote in my area today, this is not acceptable in a modern democracy #voting #fail",
    "winning candidate spent twice as much as opponent, money in politics is a serious problem #elections",
    "exit polls were completly wrong again, media needs to stop treating them as reliable #ElectionResults",
    "promises made during campaing will be forgotten within the first month, always the same story #politics",

    # --- NEUTRALNE ---
    "election comission confirmed final voter turnout at 61% nationwide #ElectionResults #stats",
    "winning candidate recieved 52% of the popular vote according to official results #ElectionDay2024",
    "new parliament will hold its first session on the 15th of next month #politics #government",
    "international observers reported no major irregularities during the voting process #elections #democracy",
    "exit polls suggested a closer race than the final results showed #ElectionNight",
    "three candidates competed in the final round of the presidential election #politics",
    "election spending totaled aproximately 4 billion dollars across all campaigns this cycle #elections",
    "new goverment will need to form a coalition to secure a parlamentary majority #politics #coalition",
    "official results expected to be certified within the next ten business days #ElectionResults",
    "voter registration deadline was extended by one week before the election #vote #elections",
    "winning party secured 287 seats in the lower house according to projections #parliament #ElectionResults",
    "results in three districts are still being counted due to technical dificulties #ElectionNight",
    "candidate conceded the election in a brief statement early this morning #politics #ElectionResults",
    "runoff election scheduled for next month in districts where no candidate reached the threshold #elections",
    "new electoral map shows significant shifts compared to the previous election cycle #politics #data",
    "constitutional court will review two disputed districts at the request of the losing party #elections #law",
    "average age of newly elected parlamentarians is 47, down from 52 in the previous term #politics",
    "campaign finance reports must be submitted within 30 days of the election conclusion #elections #law",
    "three regions reported record low turnout compared to the previous two election cycles #ElectionDay",
    "goverment transition team will begin work on monday according to official sources #politics #elections",
]

df = pd.DataFrame({"tweet": tweets})
df.to_csv("sample_tweets_elections.csv", index=False)
print(f"Zapisano {len(df)} tweetów do sample_tweets_elections.csv")