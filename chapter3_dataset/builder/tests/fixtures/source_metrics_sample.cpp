namespace fixtures {

class Base {};

// Worker documentation.
class Worker : public Base {
    int total;
    static int shared;

public:
    int score(int value) {
        for (int index = 0; index < value; ++index) {
            if (index > 3 && total > 0) {
                total += index;
            }
        }
        return total;
    }
};

int score(int value) {
    return value;
}

}  // namespace fixtures
