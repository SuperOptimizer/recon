# published chunk ids for the three xy crops (slice s, rows r0.., cols c0.., 1024 each)
for s,r0,c0 in ((9300,3118,3732),(9650,3140,3739),(10000,3083,3703)):
    for y in range(r0//128,(r0+1023)//128+1):
        for x in range(c0//128,(c0+1023)//128+1): print(s//128,y,x)
