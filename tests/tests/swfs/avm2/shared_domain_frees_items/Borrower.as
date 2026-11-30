package {
	import flash.display.MovieClip;

	public class Borrower extends MovieClip {
		public function describe():String {
			return new Shared().name;
		}
	}
}
