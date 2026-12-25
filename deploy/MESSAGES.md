# Messages to copy into Zalo

Drafts. Replace the words in CAPITALS. Nothing here is sent by itself.

## 1. Asking the players of match 8

Ask everybody who plays in the video, not only those in the games you put on the site: all 9 games are in the
same YouTube video. Send it before the site is online.

### Tiếng Việt

> Chào mọi người! Mình đang làm một trang web xem lại các ván cầu của câu lạc bộ, bắt đầu với buổi quay NGÀY QUAY.
> Mình muốn hỏi ý kiến mọi người trước khi đưa lên.
>
> Ai có đường link đều xem được, không cần đăng nhập:
> - Ảnh từng người chơi, cắt từ video. Trang chưa ghi tên, chỉ ghi P1 đến P4.
> - Số liệu ước tính của từng người: quãng đường di chuyển, tốc độ trung bình, vị trí hay đứng trên sân, thời gian
>   ở cuối sân, chỗ đứng khi giao cầu và đỡ giao cầu, số cú ăn điểm và đánh hỏng (nếu có người ghi lại), và một lời
>   khuyên.
> - Đội hình của mỗi cặp, tỉ số, và từng pha cầu: lúc nào, ai giao, bên nào thắng.
> - Toàn bộ video trên YouTube, có tất cả các ván và mọi người trong khung hình. Video để “Không công khai”: không
>   tìm thấy khi tìm kiếm, nhưng ai có link đều xem và gửi tiếp được.
>
> Trang có yêu cầu Google và các trang tìm kiếm không hiển thị, nhưng mình không chặn được việc người khác gửi link
> hoặc chụp màn hình.
>
> Bạn có đồng ý không? Không đồng ý cũng không sao, và không cần nói lý do. Khi đó mình sẽ không đưa các ván có bạn
> lên trang, và sẽ làm mờ bạn trong video hoặc khoá video lại. Đồng ý rồi mà sau này đổi ý thì cứ nhắn mình, mình sẽ
> gỡ xuống. Bản sao lưu trên máy chủ tự xoá sau khoảng 14 ngày.

### English

> Hi everyone! I am making a web page where our club can look back at its games, starting with the session of DATE.
> I would like to ask you before I put it online.
>
> Anyone with the link can see this, without signing in:
> - A photo of each player, cut from the video. There are no names yet, only P1 to P4.
> - Estimated numbers for each player: distance moved, average speed, where you stand on the court, time at the back,
>   where you stand at the serve and when receiving, winners and mistakes (if somebody notes them), and one tip.
> - How each pair stood, the score, and every rally: when it was, who served and which side won.
> - The whole YouTube video, with all the games and everybody in the picture. It is “Unlisted”: a search does not
>   find it, but anyone with the link can watch it and pass it on.
>
> The page asks Google and other search engines not to show it, but I cannot stop people from passing on the link or
> taking screenshots.
>
> Is that OK for you? No is fine too, and you do not have to say why. Then I will keep the games you play in off the
> page, and blur you in the video or lock the video. If you say yes and change your mind later, just tell me and I
> will take it down. Backups on the server are deleted after about 14 days.

### For you: what you can really do when somebody says no

- **Leave out only one player?** Not possible: a report always shows all four. Leave out every game they play in.
- **Before the games are online:** push only the others, for example `--games 1 4`. Do the same every time after
  that: a push without `--games` sends all games.

      python3 deploy/sync.py push RECORDING_ID --games 1 4

- **When a game is already online:** save the members' corrections first, then delete the game's folder on the
  server. The report, the photos and the direct link stop working at once.

      python3 deploy/sync.py pull
      fly ssh console -c deploy/fly.toml -C "rm -r /data/RECORDING_ID/games/NUMBER"

  Taking the game out of the list on your own page is not enough: its direct link keeps working.
- **The video** is on YouTube, not on the site, and all games use the same one. Leaving out a game does not hide the
  person there. In YouTube Studio, blur them and watch the result before you share it, or set the video to
  “Private”: then no game on the site has a video. Do not trim the video: every rally's time would be wrong.
- **Backups:** Fly keeps copies of the disk for 14 days. Your own PC keeps its copy until you delete it.

## 2. The launch message to members

Send the link in the group. Send the member code separately, only to members: never in the same message as the link,
which people will pass on.

### Tiếng Việt

> Trang xem lại các ván cầu của câu lạc bộ đã có: LINK
>
> Bạn chọn một ván để xem lại từng pha, xem tỉ số, vị trí mình hay đứng và một điều nên thử.
>
> Mọi con số đều do máy ước tính từ video nên có thể sai. Mọi người sửa giúp thì số liệu sẽ đúng dần lên.
> - Góp ý: ai cũng làm được. Kéo xuống cuối báo cáo, viết vào ô “Có gì chưa đúng?” rồi bấm “Gửi”.
> - Sửa một pha cầu (dành cho thành viên): đăng nhập bằng mã thành viên ở trang đầu, mở ván, rồi bấm “Có gì sai? Sửa
>   pha này” ngay dưới video. Chọn bên thắng, hoặc “Không tính điểm” nếu đó không phải một pha cầu.
>
> Mã thành viên mình gửi riêng. Nếu đăng nhập trong Zalo không được, bạn mở link bằng Safari hoặc Chrome nhé.

### English

> The page to look back at our club's games is ready: LINK
>
> Choose a game to watch it rally by rally and see the score, where you stand on the court and one thing to try.
>
> All numbers are the computer's estimates from the video, so they can be wrong. They get better as we correct them.
> - Comments: anyone can send one. At the end of a report, write under “Is something wrong?” and tap “Send”.
> - Correcting a rally (members): sign in with the member code on the first page, open the game and tap “Something
>   wrong? Fix this rally” just below the video. Choose who won, or “Not a point” if it was not a rally.
>
> I will send the member code separately. If signing in does not work inside Zalo, open the link in Safari or Chrome.

### The code, only to members, in a separate message

> Mã thành viên: MEMBER_CODE. Bạn đừng gửi mã này ra ngoài câu lạc bộ nhé.

> Member code: MEMBER_CODE. Please do not pass it on outside the club.
